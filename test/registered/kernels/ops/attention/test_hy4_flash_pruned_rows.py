"""Pruned Hy4-Flash cache rows (`--kv-cache-format mustafar` and `attune`): the kernels, the norm,
and prefill and decode over them.

Attention over pruned rows must equal native's over the same rows stored whole. Without a GPU our
kernels run in Triton's interpreter on smaller inputs, and FlashMLA, which needs one, is replaced
by a PyTorch reference in both runs.

Author: Winston Cai.
"""

import os
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

GPU = torch.cuda.is_available()
if not GPU:
    os.environ["TRITON_INTERPRET"] = "1"  # read when a kernel is defined

from sglang.kernels.ops.attention.dsa import hy4_flash_indexpool as indexpool_kernels
from sglang.kernels.ops.kvcache.mla_pruned_rows import (
    BITMAP_WORDS,
    LATENT_DIM,
    ROPE_DIM,
    keep_largest,
    row_width,
    store_pruned_rows,
    unpack_pruned_rows,
)
from sglang.srt.configs.hy_v4_flash import SPARSE_ATTENTION, HYV4FlashTextConfig
from sglang.srt.layers.attention import dsa_backend
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.hunyuan_v4_flash import FlashWindowIndexer
from sglang.srt.remnant.hy4 import (
    PrunedDSATokenToKVPool,
    PrunedLatentNorm,
    pruned_pool_kwargs,
)
from sglang.srt.remnant.rotation import LayerMask, fold_attention
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    GPU and not is_sm90_supported(), reason="the format is supported on SM90 only"
)

DEVICE = "cuda" if GPU else "cpu"
HEADS, D_V, EPS = 8, 512, 1e-5
WINDOW, TOPK = (512, 2048) if GPU else (5, 128)
# (cached prefix, new tokens) of each request
PREFIXES = [(3000, 700), (0, 64), (90, 1)] if GPU else [(17, 6), (0, 4), (2, 1)]
SPARSE_LAYER, WINDOW_LAYER = 0, 1


def _latent(rows, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(rows, LATENT_DIM, generator=gen).bfloat16().to(DEVICE)


def _reference_keep(values, keep, magnitudes=None):
    """The largest magnitudes, the lowest coordinate first on a tie."""
    magnitudes = values.float().abs() if magnitudes is None else magnitudes
    order = magnitudes.sort(dim=-1, descending=True, stable=True).indices
    mask = torch.zeros_like(values, dtype=torch.bool).scatter(1, order[:, :keep], True)
    return torch.where(mask, values, 0)


@pytest.mark.parametrize("keep", [64, 256, 448])
def test_selection_keeps_the_largest(keep):
    values = _latent(3000 if GPU else 19)
    values[3] = 0
    values[4] = values[4].sign()  # all magnitudes tie
    assert torch.equal(keep_largest(values, keep), _reference_keep(values, keep))
    magnitudes = values.float().abs() * torch.rand(LATENT_DIM, device=DEVICE)
    magnitudes[5] = magnitudes[5].round()
    assert torch.equal(
        keep_largest(values, keep, magnitudes),
        _reference_keep(values, keep, magnitudes),
    )
    # A view into the wider latent that the projection returns.
    wide = torch.cat((values, _latent(len(values), 1)[:, :ROPE_DIM]), 1)
    view = wide[:, :LATENT_DIM]
    assert torch.equal(keep_largest(view, keep), _reference_keep(values, keep))


@pytest.mark.parametrize("keep", [64, 256, 448])
def test_rows_round_trip(keep):
    rows = 3000 if GPU else 19
    latent = _reference_keep(_latent(rows), keep)
    latent[3] = 0
    latent[4, latent[4].nonzero()[:5]] = 0  # fewer nonzeros than the row holds
    rope = _latent(rows, 1)[:, :ROPE_DIM]
    slots = torch.randperm(rows + 9, device=DEVICE)[:rows] + 1
    cache = torch.full(
        (rows + 10, 1, row_width(keep)), 7, dtype=torch.bfloat16, device=DEVICE
    )
    store_pruned_rows(cache, slots, latent[:, None], rope[:, None])
    want = torch.cat((latent, rope), 1)[:, None]
    assert torch.equal(unpack_pruned_rows(cache, slots), want)
    untouched = torch.ones(rows + 10, dtype=torch.bool, device=DEVICE)
    untouched[slots] = False
    assert (cache[untouched] == 7).all()

    dims = torch.arange(LATENT_DIM, device=DEVICE)
    bitmap = cache[slots, 0, :BITMAP_WORDS].view(torch.int16).int()
    assert torch.equal((bitmap[:, dims // 16] >> (dims % 16) & 1).bool(), latent != 0)

    picked = slots[:6].int()
    picked[2] = -1
    out_rows = torch.tensor([9, 0, 4, 3, 7, 1], device=DEVICE)
    got = unpack_pruned_rows(cache, picked, num_rows=11, out_rows=out_rows)
    valid = picked >= 0
    assert got.shape == (11, 1, LATENT_DIM + ROPE_DIM)
    assert torch.equal(got[out_rows[valid]], want[:6][valid])


def test_writes_stay_inside_their_row():
    keep = 64
    latent, rope = _latent(3)[:, None], _latent(3, 1)[:, None, :ROPE_DIM]
    latent[1] = float("nan")  # more nonzeros than the row holds
    cache = torch.zeros(5, 1, row_width(keep), dtype=torch.bfloat16, device=DEVICE)
    # Slot 0 is reserved for padding tokens and is never written.
    store_pruned_rows(cache, torch.tensor([0, 2, 0], device=DEVICE), latent, rope)
    assert cache[2].isnan().any()
    assert (cache[[0, 1, 3, 4]] == 0).all()


def _norm(cls=RMSNorm, **kwargs):
    norm = cls(LATENT_DIM, eps=EPS, **kwargs).to(DEVICE, torch.bfloat16)
    gen = torch.Generator().manual_seed(5)
    norm.weight.data.copy_(torch.rand(LATENT_DIM, generator=gen) + 0.5)
    return norm


def _published():
    override = get_context().override_server_args(
        attention_backend="flashinfer",
        dsa_prefill_backend="flashmla_sparse",
        dsa_decode_backend="flashmla_sparse",
        kv_cache_dtype="bfloat16",
        kv_cache_format="mustafar",
        kv_cache_survivors=192,
    )
    override.install()
    return override


@pytest.fixture
def published():
    override = _published()
    with get_parallel().override(
        tp_size=1, attn_tp_size=1, attn_dp_size=1, attn_dcp_rank=0
    ):
        yield
    override.restore()


def test_mustafar_prunes_the_raw_latent_before_the_norm(published):
    raw = _latent(40)
    pruned = _norm(PrunedLatentNorm, keep_count=128)(raw)
    want = _norm()(_reference_keep(raw, 128))
    assert torch.equal(pruned, want)
    assert ((pruned != 0).sum(1) <= 128).all()


def _mask(keep):
    gen = torch.Generator().manual_seed(9)
    basis = torch.linalg.qr(
        torch.randn(LATENT_DIM, LATENT_DIM, generator=gen).double()
    )[0].float()
    return LayerMask(keep, basis.T.contiguous(), basis, torch.randn(LATENT_DIM))


def test_attune_reproduces_the_latent_in_the_folded_weights(published):
    """Keys and values from pruned rotated rows are those of the row that D decodes."""
    mask, qk_nope, v_head = _mask(448), 192, 256
    weight = torch.randn(HEADS * (qk_nope + v_head), LATENT_DIM).bfloat16().to(DEVICE)
    before = weight.clone()
    attn = SimpleNamespace(
        kv_b_proj=SimpleNamespace(weight=torch.nn.Parameter(weight)),
        qk_nope_head_dim=qk_nope,
        v_head_dim=v_head,
        w_kc=torch.empty(
            HEADS, qk_nope, LATENT_DIM, dtype=torch.bfloat16, device=DEVICE
        ),
        w_vc=torch.empty(
            HEADS, v_head, LATENT_DIM, dtype=torch.bfloat16, device=DEVICE
        ).transpose(1, 2),
        kv_a_layernorm=_norm(PrunedLatentNorm, keep_count=mask.keep_count),
    )
    w_kc = attn.w_kc
    fold_attention(attn, mask)
    fold_attention(attn, mask)  # as after a weight update
    assert attn.w_kc is w_kc and torch.equal(weight, before)

    raw = _latent(50)
    normalized = _norm()(raw).double()
    encoder, decoder = (m.to(DEVICE).double() for m in (mask.encoder, mask.decoder))
    features = normalized @ encoder.T
    order = (features.abs().log() + mask.bias.to(DEVICE)).argsort(1, descending=True)
    kept = torch.zeros_like(features).scatter(1, order[:, : mask.keep_count], 1)
    decoded = (features * kept) @ decoder.T
    stored = attn.kv_a_layernorm(raw)
    assert ((stored != 0) == (kept != 0)).float().mean() > 0.999

    heads = weight.double().view(HEADS, qk_nope + v_head, LATENT_DIM)
    for folded, native in (
        (attn.w_kc, heads[:, :qk_nope]),
        (attn.w_vc.transpose(1, 2), heads[:, qk_nope:]),
    ):
        got = folded.double() @ stored.double().T
        want = native @ decoded.T
        assert (got - want).norm() < 0.01 * want.norm()


def _reference_flashmla(
    self, q_all, kv_cache, v_head_dim, page_table_1, sm_scale, attn_sink, **kwargs
):
    q = torch.cat(kwargs["q_parts"], -1) if q_all is None else q_all
    kv = kv_cache[page_table_1.clamp(min=0).long(), 0].double()  # [rows, topk, 576]
    scores = torch.einsum("nhd,nkd->nhk", q.double(), kv) * sm_scale
    scores.masked_fill_((page_table_1 < 0)[:, None], float("-inf"))
    sink = attn_sink.double()[None, :, None].expand(len(q), -1, 1)
    weights = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
    kv = kv.masked_fill((page_table_1 < 0)[..., None], 0)
    return torch.einsum("nhk,nkd->nhd", weights, kv[..., :v_head_dim])


def _reference_window(positions, pages, row_to_batch, offsets, window, topk):
    """Triton's interpreter rejects the kernel's scalar mask."""
    tokens = (positions - window + 1).clamp(min=0)[:, None] + torch.arange(topk)
    if offsets is None:
        page = (tokens // 64).clamp(max=pages.shape[1] - 1)
        values = pages[row_to_batch[:, None], page].long() * 64 + tokens % 64
    else:
        values = offsets[:, None] + tokens
    return torch.where(tokens <= positions[:, None], values, -1).int()


CONFIG = HYV4FlashTextConfig(
    architectures=["HYV4FlashForConditionalGeneration"],
    num_hidden_layers=2,
    num_attention_heads=HEADS,
    layer_types=[SPARSE_ATTENTION, "sliding_attention"],
    mlp_layer_types=["dense", "dense"],
    indexer_types=None,
    index_topk=TOPK,
    compressed_indexer_group_topk=TOPK // 4,
    compressed_indexer_candidate_topk=TOPK,
    sliding_window=WINDOW,
    engram_layer_ids=[],
)


class _Engine:
    """One DSA backend over its own pool, fed the same tokens as the other."""

    def __init__(self, pool_cls, req_to_token, **pool_kwargs):
        size = req_to_token.max().item() // 64 * 64 + 64
        self.req_to_token = req_to_token
        self.pool = pool_cls(
            size,
            page_size=64,
            kv_lora_rank=LATENT_DIM,
            dtype=torch.bfloat16,
            qk_rope_head_dim=ROPE_DIM,
            layer_num=2,
            device=DEVICE,
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=LATENT_DIM + ROPE_DIM,
            start_layer=0,
            end_layer=2,
            **pool_kwargs,
        )
        runner = SimpleNamespace(
            device=DEVICE,
            page_size=64,
            is_draft_worker=False,
            model_config=SimpleNamespace(
                hf_config=CONFIG,
                num_attention_heads=HEADS,
                qk_nope_head_dim=192,
                kv_lora_rank=LATENT_DIM,
                qk_rope_head_dim=ROPE_DIM,
                context_len=1 << 14,
            ),
            token_to_kv_pool=self.pool,
            req_to_token_pool=SimpleNamespace(
                req_to_token=req_to_token,
                row_width=req_to_token.shape[1],
                size=len(req_to_token),
            ),
            hisparse_coordinator=None,
            runner_ids=None,
            kv_cache_dtype=torch.bfloat16,
            max_running_requests=len(req_to_token),
            model=None,
        )
        self.backend = DeepseekSparseAttnBackend(runner)

    def run(self, mode, prefixes, extends, inputs):
        """Attention outputs of both layers for the next `extends` tokens."""
        backend, requests = self.backend, len(prefixes)
        seq_lens = [p + e for p, e in zip(prefixes, extends)]
        batch = SimpleNamespace(
            forward_mode=mode,
            batch_size=requests,
            seq_lens=torch.tensor(seq_lens, device=DEVICE),
            seq_lens_cpu=torch.tensor(seq_lens),
            seq_lens_sum=sum(seq_lens),
            extend_seq_lens=torch.tensor(extends, device=DEVICE),
            extend_seq_lens_cpu=list(extends),
            extend_prefix_lens_cpu=list(prefixes),
            extend_num_tokens=sum(extends),
            req_pool_indices=torch.arange(requests, device=DEVICE),
            out_cache_loc=torch.cat(
                [
                    self.req_to_token[i, p:n]
                    for i, (p, n) in enumerate(zip(prefixes, seq_lens))
                ]
            ),
            attn_dcp_metadata=None,
            attn_cp_metadata=None,
            out_cache_loc_is_physical=False,
            global_num_tokens_cpu=None,
            hy4f_layouts={},
        )
        backend.init_forward_metadata(batch)
        forward = (
            backend.forward_decode
            if mode == ForwardMode.DECODE
            else backend.forward_extend
        )
        outputs = []
        for layer_id, indices in (
            (SPARSE_LAYER, self._sparse_indices(batch, inputs["selection"])),
            (WINDOW_LAYER, self._window_indices(batch, inputs["q_nope"])),
        ):
            layer = SimpleNamespace(
                layer_id=layer_id,
                is_cross_attention=False,
                tp_q_head_num=HEADS,
                tp_k_head_num=1,
                head_dim=LATENT_DIM + ROPE_DIM,
                v_head_dim=D_V,
                scaling=0.05,
            )
            latent = inputs["latent"][layer_id][:, None]
            outputs.append(
                forward(
                    inputs["q_nope"],
                    latent,
                    latent,
                    layer,
                    batch,
                    q_rope=inputs["q_rope"],
                    k_rope=inputs["k_rope"][layer_id][:, None],
                    topk_indices=indices,
                    attn_sink=inputs["sink"],
                )
            )
        return outputs

    def _window_indices(self, batch, q):
        with patch(
            "sglang.srt.models.hunyuan_v4_flash.get_attn_backend",
            return_value=self.backend,
        ):
            return FlashWindowIndexer(WINDOW, 512 if GPU else 64)(
                None, q, None, batch, WINDOW_LAYER
            )

    def _sparse_indices(self, batch, selection):
        """`selection` holds a random draw per query and column, in [0, 1)."""
        metadata = self.backend.forward_metadata
        lengths = metadata.dsa_seqlens_expanded.long()[:, None]
        tokens = (selection * lengths).long().minimum(lengths - 1)
        # As the indexer does: a row with fewer tokens than columns ends in -1.
        count = lengths.clamp(max=TOPK)
        columns = torch.arange(TOPK, device=DEVICE)
        tokens = torch.where(lengths <= TOPK, columns, tokens)
        method = self.backend.get_topk_transform_method(batch.forward_mode)
        if method == dsa_backend.TopkTransformMethod.RAGGED:
            values = metadata.topk_indices_offset[:, None] + tokens
        else:
            rows = torch.arange(batch.batch_size, device=DEVICE)
            if batch.forward_mode != ForwardMode.DECODE:
                rows = rows.repeat_interleave(batch.extend_seq_lens)
            last = self.req_to_token.shape[1] - 1
            values = self.req_to_token[rows[:, None], tokens.clamp(max=last)]
        return torch.where(columns < count, values, -1).int()


def _inputs(tokens, seed):
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, generator=gen).bfloat16().to(DEVICE)

    keeps = (192, 192)
    return dict(
        q_nope=randn(tokens, HEADS, LATENT_DIM),
        q_rope=randn(tokens, HEADS, ROPE_DIM),
        latent=[_reference_keep(randn(tokens, LATENT_DIM), keep) for keep in keeps],
        k_rope=[randn(tokens, ROPE_DIM) for _ in keeps],
        sink=torch.linspace(-1, 1, HEADS, device=DEVICE),
        selection=torch.rand(tokens, TOPK, generator=gen).to(DEVICE),
    )


def test_attention_equals_native_over_the_same_rows(published):
    requests, prefixes = len(PREFIXES), [p for p, _ in PREFIXES]
    extends = [e for _, e in PREFIXES]
    width = max(p + e for p, e in PREFIXES) + 2
    gen = torch.Generator().manual_seed(1)
    # Whole 64-token pages, as the allocator hands them out.
    pages = -(-width // 64)
    order = torch.randperm(requests * pages, generator=gen).view(requests, pages) + 1
    slots = order[:, :, None] * 64 + torch.arange(64)
    req_to_token = slots.view(requests, -1).int().to(DEVICE)

    with ExitStack() as stack:
        if not GPU:
            stack.enter_context(
                patch.object(torch.cuda, "get_device_capability", lambda *_: (9, 0))
            )
            stack.enter_context(
                patch.object(
                    DeepseekSparseAttnBackend,
                    "_forward_flashmla_sparse",
                    _reference_flashmla,
                )
            )
            stack.enter_context(patch.object(dsa_backend, "_cat", torch.cat))
            stack.enter_context(
                patch.object(indexpool_kernels, "window_indices", _reference_window)
            )
            stack.enter_context(
                patch.object(
                    DeepseekSparseAttnBackend, "_build_topk_v2_plan", lambda *_: None
                )
            )
        native = _Engine(DSATokenToKVPool, req_to_token)
        pruned = _Engine(
            PrunedDSATokenToKVPool, req_to_token, **pruned_pool_kwargs(CONFIG, [0, 1])
        )
        for buffer in pruned.pool.kv_buffer:
            assert buffer.shape[1:] == (1, row_width(192))
        lengths = [p + e for p, e in PREFIXES]
        steps = [
            # Prefixes first, without a cached prefix; then the rest; then two decode steps.
            (ForwardMode.EXTEND, [0] * requests, [max(p, 1) for p in prefixes]),
            (ForwardMode.EXTEND, prefixes, extends),
            (ForwardMode.DECODE, lengths, [1] * requests),
            (ForwardMode.DECODE, [n + 1 for n in lengths], [1] * requests),
        ]
        for seed, (mode, before, new) in enumerate(steps):
            inputs = _inputs(sum(new), seed)
            want = native.run(mode, before, new, inputs)
            got = pruned.run(mode, before, new, inputs)
            for layer_id in (SPARSE_LAYER, WINDOW_LAYER):
                assert want[layer_id].isfinite().all() and want[layer_id].any()
                assert torch.equal(got[layer_id], want[layer_id]), (mode, layer_id)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
