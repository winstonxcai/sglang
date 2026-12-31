"""Pruned Qwen4 cache rows (`--kv-cache-format mustafar` and `attune`): the kernels, and QSA over them.

Every check compares with the same computation on dense tensors whose pruned coordinates are
zero. Without a GPU our kernels run in Triton's interpreter on smaller inputs, and native's
attention, which the interpreter does not reproduce, is replaced by the reference.

Author: Winston Cai.
"""

import os
import sys
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

GPU = torch.cuda.is_available()
if not GPU:
    os.environ["TRITON_INTERPRET"] = "1"  # read when a kernel is defined

from sglang.kernels.ops.kvcache.qsa_pruned_rows import (
    BITMAP_BYTES,
    HEAD_DIM,
    row_bytes,
    store_pruned_rows,
    unpack_pruned_rows,
)
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_module
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.remnant import qwen4 as remnant_qwen4
from sglang.srt.remnant.qwen4 import PrunedMHATokenToKVPool, context_groups
from sglang.srt.remnant.rotation import KVBasis, LayerMask
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    GPU and not is_sm90_supported(), reason="the format is supported on SM90 only"
)

DEVICE = "cuda" if GPU else "cpu"
Q_HEADS, KV_HEADS = 16, 2
TOPK = 2051 if GPU else 19
CONTEXTS = [7, 2051, 2052, 9000] if GPU else [7, 19, 40]
POOL_SLOTS = 1 << 15 if GPU else 256
LAYER = SimpleNamespace(
    layer_id=3, tp_q_head_num=Q_HEADS, head_dim=HEAD_DIM, scaling=HEAD_DIM**-0.5
)


class _FakeCudaTensor(torch.Tensor):
    """A CPU tensor that takes the backend's CUDA branches."""

    is_cuda = True


def _rows(count, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(count, KV_HEADS, HEAD_DIM, generator=gen).bfloat16().to(DEVICE)


def _prune(rows, keep):
    """Keep the largest magnitudes, the lowest coordinate first on a tie, in FP8."""
    order = rows.float().abs().sort(dim=-1, descending=True, stable=True).indices
    mask = torch.zeros_like(rows, dtype=torch.bool).scatter(-1, order[..., :keep], True)
    return torch.where(mask, rows.to(torch.float8_e4m3fn).float(), 0.0), mask


def _mask(keep_count, seed):
    """A trained mask whose encoder, unlike its orthogonal decoder, is any matrix."""
    gen = torch.Generator().manual_seed(seed)
    shape = (2, KV_HEADS, HEAD_DIM, HEAD_DIM)
    decoder = torch.linalg.qr(torch.randn(shape, generator=gen)).Q.contiguous()
    encoder = decoder.mT + 0.01 * torch.randn(shape, generator=gen)
    bias = 0.3 * torch.randn(shape[:-1], generator=gen)
    return LayerMask(keep_count, encoder.contiguous(), decoder, bias)


def _store_rotated(rows, mask, part):
    """What an Attune row of a [rows, KV heads, 256] key (part 0) or value (1) must hold."""
    encoder, bias = mask.encoder[part].to(DEVICE), mask.bias[part].to(DEVICE)
    x = torch.einsum("nhd,hed->nhe", rows.float(), encoder)
    chosen = (x.abs() * bias.exp()).topk(mask.keep_count // 2, dim=-1).indices
    kept = torch.zeros_like(x).scatter(-1, chosen, x.gather(-1, chosen))
    kept *= x.norm(dim=-1, keepdim=True) / kept.norm(dim=-1, keepdim=True)
    return kept.to(torch.float8_e4m3fn).float()


def test_rotations_match_exact_ones():
    mask = _mask(128, 8)
    basis = KVBasis.from_mask(mask, slice(None), DEVICE)
    q = _rows(33 * Q_HEADS // KV_HEADS, 5).view(33, Q_HEADS, HEAD_DIM)
    group = Q_HEADS // KV_HEADS
    k, v = (d.double().to(DEVICE).repeat_interleave(group, dim=0) for d in mask.decoder)
    for got, want in (
        (basis.rotate_query(q), torch.einsum("nhd,hde->nhe", q.double(), k)),
        (basis.restore_output(q), torch.einsum("nhd,hed->nhe", q.double(), v)),
    ):
        assert got.dtype == torch.bfloat16
        # Rounding to BF16 alone gives 1.7e-3.
        assert (got.double() - want).norm() / want.norm() < 3e-3


def test_rotated_rows_round_trip():
    count, keep_count = 5000 if GPU else 37, 128
    mask, rows = _mask(keep_count, 8), _rows(count, 1)
    cache = torch.zeros(
        count + 1,
        KV_HEADS,
        row_bytes(keep_count // 2),
        dtype=torch.float8_e4m3fn,
        device=DEVICE,
    )
    slots = torch.randperm(count, device=DEVICE) + 1
    store_pruned_rows(
        rows,
        slots,
        cache,
        encoder=mask.encoder[0].mT.to(DEVICE),
        selection=mask.bias[0].exp().to(DEVICE),
    )
    lengths = torch.tensor([count], dtype=torch.int32, device=DEVICE)
    out = [torch.zeros_like(rows) for _ in range(2)]
    unpack_pruned_rows(
        cache,
        cache,
        slots[None].int(),
        torch.zeros(1, dtype=torch.int64, device=DEVICE),
        lengths,
        F.pad(lengths, (1, 0)),
        *out,
        max_count=count,
    )
    want = _store_rotated(rows, mask, 0)
    assert ((out[0] != 0).sum(-1) <= keep_count // 2).all()
    # Products round differently here and there, which can flip a near tie or a code.
    assert (out[0].float() == want).float().mean() > 0.999


@pytest.mark.parametrize("keep", [32, 128, 224])
def test_rows_round_trip(keep):
    count = 5000 if GPU else 37
    k, v = _rows(count, 1), _rows(count, 2)
    k[3] = 0
    k[4] = k[4].sign()  # all magnitudes tie
    slots = torch.randperm(count + 8, device=DEVICE)[:count] + 1
    caches = [
        torch.zeros(
            count + 9,
            KV_HEADS,
            row_bytes(keep),
            dtype=torch.float8_e4m3fn,
            device=DEVICE,
        )
        for _ in range(2)
    ]
    for rows, cache in zip((k, v), caches):
        store_pruned_rows(rows, slots, cache)
    (want_k, mask), (want_v, _) = _prune(k, keep), _prune(v, keep)

    bitmap = caches[0].view(torch.uint8)[slots][..., :BITMAP_BYTES]
    dims = torch.arange(HEAD_DIM, device=DEVICE)
    assert torch.equal((bitmap[..., dims // 8] >> (dims % 8) & 1).bool(), mask)

    # Two requests, in rows 2 and 1 of the slot table, whole and then by position.
    lengths = torch.tensor([20, count - 20], dtype=torch.int32, device=DEVICE)
    table = torch.zeros(3, count, dtype=torch.int32, device=DEVICE)
    table[2, :20], table[1, : count - 20] = slots[:20], slots[20:]
    table_rows = torch.tensor([2, 1], device=DEVICE)
    out = [torch.ones_like(k).to(torch.float8_e4m3fn) for _ in range(2)]
    starts = torch.tensor([0, 20, count], dtype=torch.int32, device=DEVICE)
    unpack_pruned_rows(
        *caches, table, table_rows, lengths, starts, *out, max_count=count - 20
    )
    assert torch.equal(out[0].float(), want_k) and torch.equal(out[1].float(), want_v)

    positions = torch.full((2, 21), -1, dtype=torch.int32, device=DEVICE)
    positions[0, :3] = torch.tensor([19, 0, 7])
    positions[1, :16] = torch.arange(16, device=DEVICE).flip(0)
    starts = torch.tensor([0, 3, 19], dtype=torch.int32, device=DEVICE)
    out = [torch.ones_like(k[:25]) for _ in range(2)]
    unpack_pruned_rows(
        *caches,
        table,
        table_rows,
        lengths,
        starts,
        *out,
        max_count=21,
        indices=positions,
    )
    chosen = torch.tensor([19, 0, 7, *range(35, 19, -1)], device=DEVICE)
    for got, want in zip(out, (want_k, want_v)):
        assert torch.equal(got[:19].float(), want[chosen])
        assert (got[19:] == 1).all()  # nothing is written past the last request


def test_padding_rows_are_not_stored():
    """Every padding row of a CUDA graph has slot 0. Two of them written at once left a bitmap with
    too many bits, whose reader took the next vector's bitmap for codes, among them NaN."""
    cache = torch.zeros(
        3, KV_HEADS, row_bytes(128), dtype=torch.float8_e4m3fn, device=DEVICE
    )
    rows = _rows(3, 4)
    store_pruned_rows(rows, torch.tensor([0, 2, 0], device=DEVICE), cache)
    assert not cache.view(torch.uint8)[:2].any()
    assert cache.view(torch.uint8)[2].any(-1).all()


@pytest.mark.skipif(not GPU, reason="a limit of CUDA's launch grid")
def test_unpacks_the_longest_context():
    """1,048,576 tokens, the longest context served, are 65,536 blocks of columns."""
    length, slots = 1 << 20, 1024
    rows = _rows(slots, 3)
    cache = torch.zeros(
        slots + 1, KV_HEADS, row_bytes(128), dtype=torch.float8_e4m3fn, device=DEVICE
    )
    store_pruned_rows(rows, torch.arange(slots, device=DEVICE) + 1, cache)
    table = (torch.arange(length, dtype=torch.int32, device=DEVICE) % slots + 1)[None]
    lengths = torch.tensor([length], dtype=torch.int32, device=DEVICE)
    out = [
        torch.zeros(
            length, KV_HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE
        )
        for _ in range(2)
    ]
    unpack_pruned_rows(
        cache,
        cache,
        table,
        torch.zeros(1, dtype=torch.int64, device=DEVICE),
        lengths,
        F.pad(lengths, (1, 0)),
        *out,
        max_count=length,
    )
    want = _prune(rows, 128)[0]
    for got in out:
        for part in got.split(slots * 128):
            assert (part.float().view(-1, *want.shape) == want).all()


def _fake_flash_attn(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, **_):
    out = []
    for row, (start, end) in enumerate(zip(cu_seqlens_k[:-1], cu_seqlens_k[1:])):
        out.append(_attend(q[row], k[start:end], v[start:end], softmax_scale))
    return torch.stack(out).to(q.dtype)


def _fake_prefill(q, k, v, indices, cu_q, cu_k, lengths, scale, max_q):
    out = []
    for row in range(q.shape[0]):
        request = int((cu_q[1:] <= row).sum())
        chosen = indices[row][indices[row] >= 0].long()
        assert (chosen < lengths[request]).all()
        chosen += cu_k[request]
        out.append(_attend(q[row], k[chosen], v[chosen], scale))
    return torch.stack(out).to(q.dtype)


def _attend(q, k, v, scale):
    group = Q_HEADS // KV_HEADS
    k, v = (x.float().repeat_interleave(group, dim=1) for x in (k, v))
    scores = torch.einsum("hd,nhd->hn", q.float(), k) * scale
    return torch.einsum("hn,nhd->hd", scores.softmax(-1), v)


class _Case:
    """A backend on a pruned pool, and dense copies of what each request should read."""

    def __init__(self, monkeypatch, survivors, graph_rows=0, rotated=False):
        if not GPU:
            monkeypatch.setattr(
                qsa_backend_module,
                "_resolve_flash_attn_varlen_func",
                lambda: _fake_flash_attn,
            )
            monkeypatch.setattr(
                qsa_backend_module, "sparse_gqa_fwd_interface_triton_ck", _fake_prefill
            )
        self.keep = survivors // 2
        # The other layer keeps another count, as under a global budget.
        self.masks = [_mask(survivors, 8), _mask(192, 9)] if rotated else []
        budget = {} if survivors == 256 else {LAYER.layer_id: survivors, 7: 192}
        monkeypatch.setattr(remnant_qwen4, "layer_survivors", lambda: budget)
        monkeypatch.setattr(
            remnant_qwen4,
            "get_model",
            lambda: SimpleNamespace(kv_cache_survivors=survivors),
        )
        monkeypatch.setattr(
            remnant_qwen4, "get_parallel", lambda: SimpleNamespace(attn_tp_rank=0)
        )
        self.pool = HybridLinearKVPool(
            size=POOL_SLOTS - 64,
            dtype=torch.float8_e4m3fn,
            page_size=64,
            head_num=KV_HEADS,
            head_dim=HEAD_DIM,
            full_attention_layer_ids=[LAYER.layer_id, 7],
            device=DEVICE,
            mamba_pool=SimpleNamespace(),
            full_kv_pool_class=partial(PrunedMHATokenToKVPool, masks=self.masks),
        )
        slots = torch.randperm(POOL_SLOTS - 64) + 64
        self.table = torch.zeros(9, max(CONTEXTS), dtype=torch.int32, device=DEVICE)
        for request, context in enumerate(CONTEXTS):
            self.table[request + 1, :context], slots = slots[:context], slots[context:]
        self.backend = QwenSparseAttnBackend(
            SimpleNamespace(
                token_to_kv_pool=self.pool,
                req_to_token_pool=SimpleNamespace(req_to_token=self.table),
            )
        )
        self.backend._cuda_graph_max_tokens = graph_rows
        self.k = [_rows(c, 10 + i) for i, c in enumerate(CONTEXTS)]
        self.v = [_rows(c, 20 + i) for i, c in enumerate(CONTEXTS)]

    def query(self, rows):
        q = _rows(rows * Q_HEADS // KV_HEADS, 5).view(rows, Q_HEADS, HEAD_DIM) * 4
        return q if GPU else q.as_subclass(_FakeCudaTensor)

    def slots(self, spans):
        return torch.cat([self.table[r + 1, a:b] for r, (a, b) in enumerate(spans)])

    def batch(self, spans, **fields):
        """The tokens `spans[r]` of every request r, as one forward batch."""
        new = [b - a for a, b in spans]
        return SimpleNamespace(
            out_cache_loc=self.slots(spans),
            extend_seq_lens=torch.tensor(new, device=DEVICE),
            extend_seq_lens_cpu=new,
            seq_lens_cpu=[b for _, b in spans],
            req_pool_indices=torch.arange(1, len(spans) + 1, device=DEVICE),
            **fields,
        )

    def new_kv(self, spans):
        return (
            torch.cat([x[r][a:b] for r, (a, b) in enumerate(spans)])
            for x in (self.k, self.v)
        )

    def as_read(self, rows, part):
        """Rows as attention must see them: pruned, and back in the model's basis."""
        if not self.masks:
            return _prune(rows, self.keep)[0]
        stored = _store_rotated(rows, self.masks[0], part)
        decoder = self.masks[0].decoder[part].to(DEVICE)
        return torch.einsum("nhd,hed->nhe", stored, decoder)

    def stored(self, rows, part):
        """Rows as the cache holds them, dense."""
        if not self.masks:
            return _prune(rows, self.keep)[0]
        return _store_rotated(rows, self.masks[0], part)

    def held(self, ends):
        """E4M3 keys and values that the cache holds, up to `ends[r]` for each request r.

        They must be the rows of `stored`, but for the near ties and codes that a product with
        the encoder rounds differently in a batch of another size.
        """
        lengths = torch.tensor(ends, dtype=torch.int32, device=DEVICE)
        shape = (sum(ends), KV_HEADS, HEAD_DIM)
        out = [
            torch.zeros(shape, dtype=torch.float8_e4m3fn, device=DEVICE)
            for _ in range(2)
        ]
        pool = self.pool.full_kv_pool
        unpack_pruned_rows(
            pool.k_buffer[0],
            pool.v_buffer[0],
            self.table,
            torch.arange(1, len(ends) + 1, device=DEVICE),
            lengths,
            F.pad(lengths.cumsum(0), (1, 0)).int(),
            *out,
            max_count=max(ends),
        )
        for part, (got, rows) in enumerate(zip(out, (self.k, self.v))):
            want = torch.cat([self.stored(r[:end], part) for r, end in zip(rows, ends)])
            same = (got.float() == want).double().mean()
            assert same >= (0.999 if self.masks else 1)
        return out

    @property
    def basis(self):
        return remnant_qwen4.layer_basis(self.pool, LAYER.layer_id)

    def expected(self, q, selection, requests, held=None):
        """With `held` rows, [key, value] of one tensor a request, attention runs over those and
        the backend's own rotations go around it, so that only the attention kernel's rounding is
        left out. BF16 rotations have a test of their own."""
        out = []
        if held:
            q = self.basis.rotate_query(q)
        for row, request in enumerate(requests):
            chosen = selection[row][selection[row] >= 0].long()
            k, v = (
                held[part][request][chosen].float()
                if held
                else self.as_read(x[request][chosen], part)
                for part, x in enumerate((self.k, self.v))
            )
            out.append(_attend(q[row], k, v, LAYER.scaling))
        out = torch.stack(out)
        return self.basis.restore_output(out) if held else out


def _select(lengths):
    """Up to TOPK positions below each query's length, then -1."""
    gen = torch.Generator().manual_seed(6)
    rows = torch.full((len(lengths), TOPK), -1, dtype=torch.int32)
    for row, length in zip(rows, lengths):
        chosen = torch.randperm(length, generator=gen)[:TOPK].sort().values
        row[: chosen.numel()] = chosen
    return rows.to(DEVICE)


def _check(out, want, rotated=False):
    if (
        rotated
    ):  # BF16 products with the basis round every value of the query and the output
        out = out.as_subclass(torch.Tensor).float().view_as(want)
        assert (out - want).norm() / want.norm() < 1e-2
        return
    torch.testing.assert_close(
        out.as_subclass(torch.Tensor).float().view_as(want), want, atol=5e-3, rtol=2e-2
    )


def _native_prefill(case, k, v, q, selection, spans):
    """Native's chunk kernel on the cached rows of every request up to its span's end, dense in FP8.

    Rotated rows are read with the rotated query, and the output is rotated back.
    """
    lengths = torch.tensor([b for _, b in spans], dtype=torch.int32, device=DEVICE)
    new = torch.tensor([b - a for a, b in spans], dtype=torch.int32, device=DEVICE)
    cu_q, cu_k = (F.pad(x.cumsum(0), (1, 0)).int() for x in (new, lengths))
    out = qsa_backend_module.sparse_gqa_fwd_interface_triton_ck(
        case.basis.rotate_query(q),
        k,
        v,
        selection,
        cu_q,
        cu_k,
        lengths,
        LAYER.scaling,
    )
    return case.basis.restore_output(out.view_as(q))


@pytest.mark.parametrize(
    "survivors, grouped, rotated",
    [
        (64, False, False),
        (256, False, False),
        (384, False, False),
        (448, False, False),
        (256, True, False),
        (128, False, True),
    ],
)
def test_prefill_reads_pruned_context(monkeypatch, survivors, grouped, rotated):
    """A first chunk attends to its own pruned rows, later ones to the prefix's too.

    On a GPU the output must equal, bit for bit, native's kernel on the dense FP8 rows: it
    rounds queries and probabilities to BF16, so against the reference it is only close.
    Unpacked in groups, smaller calls may round in another order.
    """
    if grouped:
        monkeypatch.setattr(remnant_qwen4, "MAX_UNPACKED_TOKENS", sum(CONTEXTS[:2]))
    case = _Case(monkeypatch, survivors, rotated=rotated)
    ends = [(0, c * 2 // 3, c) for c in CONTEXTS]
    # Few enough queries that only the blocks they select are unpacked.
    small = [(c - max(1, c // 20), c) for c in CONTEXTS]
    assert sum(b - a for a, b in small) <= remnant_qwen4.MAX_MARKING_QUERIES
    for spans in ([e[:2] for e in ends], [e[1:] for e in ends], small):
        queries = [(r, p) for r, (a, b) in enumerate(spans) for p in range(a, b)]
        selection = _select([p + 1 for _, p in queries])
        q = case.query(len(queries))
        out = case.backend.forward_extend(
            q.flatten(1),
            *case.new_kv(spans),
            LAYER,
            case.batch(spans, forward_mode=ForwardMode.EXTEND),
            topk_indices=selection,
        )
        filled = [b for _, b in spans]
        rows = case.held(filled) if GPU else None
        # A few hundred queries at most: the reference is a loop.
        picked = torch.arange(0, len(queries), max(1, len(queries) // 200))
        want = case.expected(
            q.as_subclass(torch.Tensor)[picked],
            selection[picked],
            [queries[i][0] for i in picked],
            held=[x.split(filled) for x in rows] if GPU and rotated else None,
        )
        if GPU:
            native = _native_prefill(case, *rows, q, selection, spans)
            assert grouped or torch.equal(out.view_as(native), native)
            error = (out[picked].float().view_as(want) - want).norm() / want.norm()
            assert error < 1e-2  # measured on an H200: 4e-3
        else:
            _check(out[picked], want, rotated)


def test_context_groups_bound_the_unpacked_tokens(monkeypatch):
    """A prefill batch of long contexts must not be unpacked at once: it can exceed the GPU."""
    monkeypatch.setattr(remnant_qwen4, "MAX_UNPACKED_TOKENS", 10)
    assert context_groups([4, 6, 1, 25, 3, 7]) == [(0, 2), (2, 3), (3, 4), (4, 6)]
    assert context_groups([25]) == [(0, 1)]


def _decode_metadata(rows, in_graph=False):
    return SimpleNamespace(
        sequence_lengths=torch.tensor(CONTEXTS, dtype=torch.int32, device=DEVICE),
        row_req_pool_indices=None,
        is_cuda_graph=in_graph,
        topk_valid_counts=torch.zeros(rows, dtype=torch.int32, device=DEVICE),
        fa2_cu_seqlens_k=torch.zeros(rows + 1, dtype=torch.int32, device=DEVICE),
        fa2_cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32, device=DEVICE),
    )


def _fill(case, layer_id=LAYER.layer_id):
    spans = [(0, c) for c in CONTEXTS]
    layer = SimpleNamespace(layer_id=layer_id)
    case.pool.set_kv_buffer(layer, case.slots(spans), *case.new_kv(spans))


@pytest.mark.parametrize(
    "survivors, rotated",
    [(64, False), (256, False), (384, False), (448, False), (128, True)],
)
def test_decode_reads_pruned_context(monkeypatch, survivors, rotated):
    case = _Case(monkeypatch, survivors, rotated=rotated)
    _fill(case)
    rows = len(CONTEXTS)
    spans = [(c - 1, c) for c in CONTEXTS]
    for x in (case.k, case.v):  # the step's own token is written before it is read
        for request in range(rows):
            x[request][-1] = -x[request][-1]
    selection, q = _select(CONTEXTS), case.query(rows)
    case.backend.forward_metadata = _decode_metadata(rows)
    out = case.backend.forward_decode(
        q.flatten(1),
        *case.new_kv(spans),
        LAYER,
        case.batch(spans, forward_mode=ForwardMode.DECODE),
        topk_indices=selection,
    )
    want = case.expected(q.as_subclass(torch.Tensor), selection, range(rows))
    _check(out, want, rotated)


@pytest.mark.skipif(not GPU, reason="needs CUDA graphs")
def test_decode_graph_replay(monkeypatch):
    """A captured step must read the pool, positions and query of each replay."""
    rows = len(CONTEXTS)
    case = _Case(monkeypatch, 256, graph_rows=rows)
    selection, q = _select(CONTEXTS), case.query(rows)
    case.backend.forward_metadata = _decode_metadata(rows, in_graph=True)
    batch = case.batch([(c - 1, c) for c in CONTEXTS])
    run = partial(
        case.backend._forward_paged_attention, q, LAYER, batch, topk_indices=selection
    )
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    _fill(case)
    q.neg_()
    selection.copy_(torch.where(selection >= 0, selection.flip(0) % 5, -1))
    graph.replay()
    torch.cuda.synchronize()
    _check(out, case.expected(q, selection, range(rows)))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
