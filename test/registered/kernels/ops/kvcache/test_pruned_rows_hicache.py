"""HiCache of pruned rows (`--kv-cache-format`): a page keeps its bytes on the way to host memory
and back, on both models' pools, with rows of one width and of several.

Without a GPU native's copy kernels are replaced by plain copies.

Author: Winston Cai.
"""

import ctypes
import sys
from types import SimpleNamespace

import pytest
import torch

GPU = torch.cuda.is_available()

from sglang.test.test_utils import maybe_stub_sgl_kernel

if not GPU:
    maybe_stub_sgl_kernel()

from sglang.kernels.ops.kvcache import inkling2_pruned_rows, qsa_pruned_rows
from sglang.srt.mem_cache.pool_host import mha
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKVPoolHost,
    get_mha_host_pool_cls,
    prepare_mha_write_back_staging,
)
from sglang.srt.remnant import inkling2, qwen4
from sglang.srt.remnant.host import MixedRowPoolHost
from sglang.srt.remnant.rotation import LayerMask
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

DEVICE = "cuda" if GPU else "cpu"
PAGES = 12
LAYERS = [3, 7, 11, 15]
UNIFORM, MIXED = [256] * 4, [64, 192, 128, 64]


def _masks(counts, heads, dim):
    eye = torch.eye(dim).expand(2, heads, dim, dim)
    return [LayerMask(n, eye, eye, torch.zeros(2, heads, dim)) for n in counts]


def _qwen4_pool(monkeypatch, counts):
    monkeypatch.setattr(
        qwen4, "get_parallel", lambda: SimpleNamespace(attn_tp_rank=0, attn_tp_size=1)
    )
    heads, page = 2, 64
    pool = qwen4.PrunedMHATokenToKVPool(
        size=(PAGES - 1) * page,
        page_size=page,
        dtype=torch.float8_e4m3fn,
        head_num=heads,
        head_dim=qsa_pruned_rows.HEAD_DIM,
        layer_num=len(counts),
        device=DEVICE,
        enable_memory_saver=False,
        masks=_masks(counts, heads, qsa_pruned_rows.HEAD_DIM),
    )
    return pool, [heads * qsa_pruned_rows.row_bytes(n // 2) for n in counts]


def _inkling2_pool(monkeypatch, counts):
    heads, page, dim = 8, 128, inkling2_pruned_rows.HEAD_DIM
    masks = dict(zip(LAYERS, _masks(counts, heads, dim)))
    monkeypatch.setattr(inkling2, "layer_masks", lambda _: masks)
    monkeypatch.setattr(
        inkling2, "get_model", lambda: SimpleNamespace(kv_cache_survivors=256)
    )
    monkeypatch.setattr(inkling2, "layer_survivors", dict)
    monkeypatch.setattr(
        inkling2, "get_parallel", lambda: SimpleNamespace(attn_tp_rank=0)
    )
    pool = inkling2.PrunedVectorKVPool(
        size=(PAGES - 1) * page,
        page_size=page,
        dtype=torch.float8_e4m3fn,
        head_num=heads,
        head_dim=dim,
        layer_num=len(counts),
        device=DEVICE,
        enable_memory_saver=False,
        layer_ids=LAYERS,
        kv_heads=heads,
    )
    return pool, [heads * inkling2_pruned_rows.vector_bytes(n // 4) for n in counts]


POOLS = dict(qwen4=_qwen4_pool, inkling2=_inkling2_pool)


def _copy_layer(*, src_k, dst_k, src_v, dst_v, src_indices, dst_indices, layer_id, **_):
    for src, dst in ((src_k, dst_k), (src_v, dst_v)):
        dst[dst_indices] = src[src_indices, layer_id]


def _copy_all_layers(
    *,
    src_k_layers,
    dst_k,
    src_v_layers,
    dst_v,
    src_indices,
    dst_indices,
    item_size,
    **_,
):
    for pointers, dst in ((src_k_layers, dst_k), (src_v_layers, dst_v)):
        for layer, pointer in enumerate(pointers.tolist()):
            for source, target in zip(src_indices.tolist(), dst_indices.tolist()):
                ctypes.memmove(
                    dst[target, layer].data_ptr(),
                    pointer + source * item_size,
                    item_size,
                )


@pytest.fixture(autouse=True)
def _run_without_gpu(monkeypatch):
    if GPU:
        return
    monkeypatch.setattr(mha, "transfer_kv_per_layer_pf_lf", _copy_layer, raising=False)
    monkeypatch.setattr(
        mha, "transfer_kv_all_layer_lf_pf", _copy_all_layers, raising=False
    )


def _host(pool, **capacity):
    """The host pool as HiCache's assembly builds it."""
    (pool_info,) = pool.get_device_pool_infos()
    info = pool_info.buffer_info
    info.validate(layer_ids=pool_info.layer_ids)
    options = dict(host_to_device_ratio=2, host_size=0) | capacity
    return get_mha_host_pool_cls(info)(
        info,
        **options,
        page_size=pool.page_size,
        layout="page_first",
        pin_memory=GPU,
        device_capacity_tokens=pool.size,
        start_layer=pool.start_layer,
        end_layer=pool.end_layer,
        write_back_staging=prepare_mha_write_back_staging(
            info, layer_num=pool.layer_num, page_size=pool.page_size
        ),
    )


def _slots(pages, page_size):
    return (
        torch.tensor(pages)[:, None] * page_size + torch.arange(page_size)
    ).flatten()


def _bytes(buffer):
    return buffer.view(torch.uint8).flatten(1)


@pytest.mark.parametrize("counts", [UNIFORM, MIXED], ids=["uniform", "mixed"])
@pytest.mark.parametrize("model", POOLS)
def test_pages_keep_their_bytes(monkeypatch, model, counts):
    pool, widths = POOLS[model](monkeypatch, counts)
    buffers = [*pool.k_buffer, *pool.v_buffer]
    torch.manual_seed(1)
    for buffer in buffers:
        _bytes(buffer).copy_(torch.randint(0, 256, _bytes(buffer).shape))
    before = [_bytes(buffer).clone() for buffer in buffers]
    host = _host(pool)
    try:
        assert isinstance(
            host, MixedRowPoolHost if counts is MIXED else MHATokenToKVPoolHost
        )
        # Host memory per token is the pruned rows' size, not the unpacked one.
        assert host.get_size_per_token() == 2 * sum(widths)
        assert host.size >= 2 * pool.size
        if GPU:
            assert host.can_use_write_back_jit
            # No layer may fall to the slow load kernel (job 161: 9 GB/s instead of 45).
            assert all(part.can_use_jit for part in getattr(host, "parts", [host]))

        source = _slots([3, 1, 8], pool.page_size).to(DEVICE)
        target = _slots([5, 9, 2], pool.page_size).to(DEVICE)
        kept = host.alloc(source.numel() + pool.page_size)[pool.page_size :]
        # As the cache controller does: the staged write-back reads host slots on the CPU.
        written = kept if host.can_use_write_back_jit else kept.to(DEVICE)
        host.backup_from_device_all_layer(pool, written, source, "kernel")
        if GPU:
            torch.cuda.synchronize()
        for buffer in buffers:
            _bytes(buffer).fill_(0xA5)
        for layer in range(
            pool.layer_num + 1
        ):  # a layer past the end is not this pool's
            host.load_to_device_per_layer(
                pool, kept.to(DEVICE), target, layer, "kernel"
            )
        if GPU:
            torch.cuda.synchronize()

        for buffer, old, width in zip(buffers, before, [*widths, *widths]):
            now = _bytes(buffer)
            assert now.shape[1] == width
            assert torch.equal(now[target], old[source])
            untouched = torch.ones(len(now), dtype=torch.bool, device=DEVICE)
            untouched[target] = False
            assert (now[untouched] == 0xA5).all()
    finally:
        host.destroy()


@pytest.mark.parametrize("counts", [UNIFORM, MIXED], ids=["uniform", "mixed"])
def test_a_fixed_size_holds_more_tokens_than_native_rows(monkeypatch, counts):
    """`--hicache-size` is in bytes, so narrower rows must buy tokens."""
    pool, widths = _qwen4_pool(monkeypatch, counts)
    size_gb = 0.01
    host = _host(pool, host_size=size_gb)
    try:
        tokens = size_gb * 1e9 / (2 * sum(widths))
        assert abs(host.size - tokens) <= 2 * pool.page_size
    finally:
        host.destroy()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
