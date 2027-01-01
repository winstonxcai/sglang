"""Pruned Qwen4 cache rows (`--kv-cache-format mustafar`): the kernels, and QSA over them.

Every check compares with the same computation on dense tensors whose pruned coordinates are
zero. Without a GPU our Triton kernels run in its interpreter on smaller inputs, and the attention
kernel, which is CUDA code, is replaced by the reference.

Author: Winston Cai.
"""

import os
import sys
from functools import partial
from types import SimpleNamespace

import pytest
import torch

GPU = torch.cuda.is_available()
if not GPU:
    os.environ["TRITON_INTERPRET"] = "1"  # read when a kernel is defined

from sglang.kernels.ops.attention.qsa_pruned_sm90 import (
    qsa_pruned_attention,
    resolve_slots,
)
from sglang.kernels.ops.kvcache.qsa_pruned_rows import (
    BITMAP_BYTES,
    HEAD_DIM,
    row_bytes,
    store_pruned_rows,
)
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_module
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.remnant.qwen4 import PrunedMHATokenToKVPool
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    GPU and not is_sm90_supported(), reason="the format is supported on SM90 only"
)

DEVICE = "cuda" if GPU else "cpu"
Q_HEADS, KV_HEADS = 16, 2
# A vector is stored group by group: 16 of every sixteenth coordinate.
ORDER = torch.arange(HEAD_DIM, device=DEVICE).view(16, 16).T.flatten()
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
    """Keep each group's largest magnitudes, the lowest coordinate first on a tie, in FP8."""
    score = (
        rows.float().abs().unflatten(-1, (16, 16))
    )  # [..., place in the group, group]
    order = score.sort(dim=-2, descending=True, stable=True).indices
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask = mask.scatter(-2, order[..., : keep // 16, :], True).flatten(-2)
    return torch.where(mask, rows.to(torch.float8_e4m3fn).float(), 0.0), mask


def _read(cache):
    """Dense vectors and masks of a cache, independent of the kernels."""
    raw, dims = cache.view(torch.uint8), torch.arange(HEAD_DIM, device=DEVICE)
    stored = (raw[..., dims // 8] >> (dims % 8) & 1).bool()
    codes = raw[..., BITMAP_BYTES:]
    rank = (stored.cumsum(-1) - 1).clamp(0, codes.shape[-1] - 1)
    values = codes.gather(-1, rank).view(torch.float8_e4m3fn).float()
    out, mask = torch.empty_like(values), torch.empty_like(stored)
    out[..., ORDER], mask[..., ORDER] = torch.where(stored, values, 0.0), stored
    return out, mask


def _cache(slots, keep):
    shape = (slots, KV_HEADS, row_bytes(keep))
    return torch.zeros(shape, dtype=torch.float8_e4m3fn, device=DEVICE)


@pytest.mark.parametrize("keep", [32, 96, 128, 224])
def test_store_keeps_each_groups_largest_values(keep):
    count = 5000 if GPU else 37
    rows = _rows(count, 1)
    rows[3] = 0
    rows[4] = rows[4].sign()  # all magnitudes tie
    slots = torch.randperm(count + 8, device=DEVICE)[:count] + 1
    cache = _cache(count + 9, keep)
    store_pruned_rows(rows, slots, cache)
    got, got_mask = _read(cache)
    want, mask = _prune(rows, keep)
    assert torch.equal(got_mask[slots], mask) and torch.equal(got[slots], want)
    untouched = torch.ones(len(cache), dtype=torch.bool, device=DEVICE)
    untouched[slots] = False
    assert not cache.view(torch.uint8)[untouched].any()


def test_padding_rows_are_not_stored():
    """Every padding row of a CUDA graph has slot 0. Two of them written at once left a bitmap with
    too many bits, whose reader took the next vector's bitmap for codes, among them NaN."""
    cache = _cache(3, 128)
    rows = _rows(3, 4)
    store_pruned_rows(rows, torch.tensor([0, 2, 0], device=DEVICE), cache)
    assert not cache.view(torch.uint8)[:2].any()
    assert cache.view(torch.uint8)[2].any(-1).all()


def test_slots_of_selected_positions():
    gen = torch.Generator().manual_seed(8)
    table = torch.randint(1, 1000, (5, 40), dtype=torch.int32, generator=gen).to(DEVICE)
    rows = torch.tensor([4, 0, 2], device=DEVICE)
    lengths = torch.tensor([40, 7, 0], dtype=torch.int32, device=DEVICE)
    indices = torch.randint(-1, 40, (3, TOPK), dtype=torch.int32, generator=gen)
    indices = indices.to(DEVICE)
    valid = (indices >= 0) & (indices < lengths[:, None])
    want = torch.where(valid, table[rows[:, None], indices.clamp(0).long()], -1)
    assert torch.equal(resolve_slots(indices, table, rows, lengths), want)


def _reference_attention(q, k_cache, v_cache, slots, scale):
    k, v = (_read(x)[0] for x in (k_cache, v_cache))
    out = torch.zeros(q.shape)
    for row, chosen in enumerate(slots):
        chosen = chosen[chosen >= 0].long()
        if chosen.numel():
            out[row] = _attend(q[row], k[chosen], v[chosen], scale)
    return out.to(q.dtype)


def _attend(q, k, v, scale):
    group = Q_HEADS // KV_HEADS
    k, v = (x.float().repeat_interleave(group, dim=1) for x in (k, v))
    scores = torch.einsum("hd,nhd->hn", q.float(), k) * scale
    return torch.einsum("hn,nhd->hd", scores.softmax(-1), v)


@pytest.mark.skipif(not GPU, reason="the attention kernel is CUDA code")
@pytest.mark.parametrize("keep", range(32, 225, 32))
@pytest.mark.parametrize("spread", [1, 200])  # of the queries' magnitudes
def test_attention_reads_rows_in_place(keep, spread):
    caches = [_cache(5001, keep) for _ in range(2)]
    for seed, cache in enumerate(caches):
        store_pruned_rows(
            _rows(5000, seed), torch.arange(1, 5001, device=DEVICE), cache
        )
    gen = torch.Generator().manual_seed(9)
    q = torch.randn(40, Q_HEADS, HEAD_DIM, generator=gen)
    q *= spread ** (torch.rand(HEAD_DIM, generator=gen) * 2 - 1)
    q = q.bfloat16().to(DEVICE)
    slots = torch.randint(1, 5001, (40, TOPK), dtype=torch.int32, generator=gen)
    slots[torch.rand(slots.shape, generator=gen) < 0.2] = -1  # holes anywhere
    slots[7], slots[8, 1:] = -1, -1
    slots = slots.to(DEVICE)
    scale = 4 / q.float().norm(dim=-1).max().item()
    out = qsa_pruned_attention(q, *caches, slots, scale).float()
    want = _reference_attention(q.float(), *caches, slots, scale).to(DEVICE)
    assert not out[7].any()
    assert (out - want).norm() / want.norm() < 5e-3


class _Case:
    """A backend on a pruned pool, and dense copies of what each request should read."""

    def __init__(self, monkeypatch, survivors, graph_rows=0, means=None):
        if not GPU:
            monkeypatch.setattr(
                qsa_backend_module, "qsa_pruned_attention", _reference_attention
            )
        self.keep = survivors // 2
        # Of LAYER, the first of the pool's two.
        self.means = (0, 0) if means is None else means[0].to(DEVICE)
        self.pool = HybridLinearKVPool(
            size=POOL_SLOTS - 64,
            dtype=torch.float8_e4m3fn,
            page_size=64,
            head_num=KV_HEADS,
            head_dim=HEAD_DIM,
            full_attention_layer_ids=[LAYER.layer_id, 7],
            device=DEVICE,
            mamba_pool=SimpleNamespace(),
            full_kv_pool_class=partial(
                PrunedMHATokenToKVPool, survivors=survivors, means=means
            ),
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
        self.k = [
            (_rows(c, 10 + i) + self.means[0]).bfloat16()
            for i, c in enumerate(CONTEXTS)
        ]
        self.v = [
            (_rows(c, 20 + i) + self.means[1]).bfloat16()
            for i, c in enumerate(CONTEXTS)
        ]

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

    def expected(self, q, selection, requests):
        out = []
        for row, request in enumerate(requests):
            chosen = selection[row][selection[row] >= 0].long()
            k, v = (
                _prune((x[request][chosen] - mean).bfloat16(), self.keep)[0] + mean
                for x, mean in zip((self.k, self.v), self.means)
            )
            out.append(_attend(q[row], k, v, LAYER.scaling))
        return torch.stack(out)


def _select(lengths):
    """Up to TOPK positions below each query's length, then -1."""
    gen = torch.Generator().manual_seed(6)
    rows = torch.full((len(lengths), TOPK), -1, dtype=torch.int32)
    for row, length in zip(rows, lengths):
        chosen = torch.randperm(length, generator=gen)[:TOPK].sort().values
        row[: chosen.numel()] = chosen
    return rows.to(DEVICE)


def _check(out, want, atol=5e-3):
    out = out.as_subclass(torch.Tensor).float().view_as(want)
    torch.testing.assert_close(out, want, atol=atol, rtol=2e-2)
    assert (out - want).norm() / want.norm() < 5e-3


# With means the output is rounded to BF16 twice, before and after the mean is added. Half a unit
# is 0.008 at the largest values here, where the two can cancel.
WITH_MEANS = 1e-2


def _means():
    """As large as the values, and different for both layers, parts, heads and coordinates."""
    gen = torch.Generator().manual_seed(30)
    return torch.randn(2, 2, KV_HEADS, HEAD_DIM, generator=gen)


@pytest.mark.parametrize(
    "survivors, means", [(64, None), (256, None), (448, None), (256, _means())]
)
def test_prefill_reads_pruned_context(monkeypatch, survivors, means):
    """A first chunk attends to its own pruned rows, later ones to the prefix's too. Fixed means
    are subtracted from a row before pruning and belong to what it reads as."""
    case = _Case(monkeypatch, survivors, means=means)
    ends = [(0, c * 2 // 3, c) for c in CONTEXTS]
    for spans in ([e[:2] for e in ends], [e[1:] for e in ends]):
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
        # A few hundred queries at most: the reference is a loop.
        picked = torch.arange(0, len(queries), max(1, len(queries) // 200))
        want = case.expected(
            q.as_subclass(torch.Tensor)[picked],
            selection[picked],
            [queries[i][0] for i in picked],
        )
        _check(out[picked], want, 5e-3 if means is None else WITH_MEANS)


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
    "survivors, means", [(64, None), (256, None), (448, None), (256, _means())]
)
def test_decode_reads_pruned_context(monkeypatch, survivors, means):
    case = _Case(monkeypatch, survivors, means=means)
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
    _check(out, want, 5e-3 if means is None else WITH_MEANS)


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
