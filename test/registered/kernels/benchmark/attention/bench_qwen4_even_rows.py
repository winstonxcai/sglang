"""Milliseconds of one Qwen4 sparse-attention layer's prefill read, at the replay's shapes. native: stock. dense: native's cache with our new reader.
old: Mustafar 256 today, which unpacks and runs native's kernel. new: rows that keep 8 of every 16 coordinates, with the new reader.
Keys and values are different tensors: one tensor for both would halve the memory traffic."""
import time, torch, triton
import torch.nn.functional as F
from sglang.kernels.jit.utils import load_jit
from sglang.kernels.ops.kvcache.qsa_pruned_rows import row_bytes, store_pruned_rows
from sglang.srt.layers.attention.qsa.sparse_attn import _resolve_prefill_slots, sparse_gqa_fwd_interface_triton_ck, sparse_gqa_paged_prefill_triton
from sglang.srt.remnant.qwen4 import prefill_from_pruned

HEADS, KV, D, TOPK, SCALE = 16, 2, 256, 2051, 256 ** -0.5
CUDA = dict(device="cuda")
torch.manual_seed(0)
MODULES = {keep: load_jit("bench_qsa_prefill", str(keep), cuda_files=["attention/bench_groups.cuh", "attention/bench_prefill.cuh"], cuda_wrappers=[("run", f"qsa_prefill::run<{keep}, {D}, {KV}>")]) for keep in (128, D)}
ORDER = torch.arange(D).view(16, 16).T.flatten().cuda()  # a group of 16 has every sixteenth coordinate


def even_rows(x):
    """8 of every 16 coordinates: bitmap, then codes, in the stored order."""
    y = x[..., ORDER].unflatten(-1, (16, 16))
    index = y.float().abs().topk(8, -1).indices.sort(-1).values
    codes = y.gather(-1, index).to(torch.float8_e4m3fn).view(torch.uint8).flatten(-2)
    bits = torch.zeros_like(y, dtype=torch.int32).scatter_(-1, index, 1).flatten(-2).unflatten(-1, (32, 8))
    return torch.cat([(bits << torch.arange(8, **CUDA)).sum(-1).to(torch.uint8), codes], -1).view(torch.float8_e4m3fn)


def dense_of(rows):
    raw = rows.view(torch.uint8); dims = torch.arange(D, **CUDA); mask = (raw[..., dims // 8] >> (dims % 8) & 1).bool()
    y = torch.where(mask, raw[..., 32:].gather(-1, (mask.cumsum(-1) - 1).clamp(0, 127)).view(torch.float8_e4m3fn).float(), 0.0)
    out = torch.empty_like(y); out[..., ORDER] = y
    return out


SLOTS = 1_560_000
native = [torch.empty(SLOTS, KV, D, dtype=torch.float8_e4m3fn, **CUDA) for _ in range(2)]
old, new = ([torch.zeros(SLOTS, KV, row_bytes(128), dtype=torch.float8_e4m3fn, **CUDA) for _ in range(2)] for _ in range(2))
assert row_bytes(128) == 160
for part in range(2):
    for at in range(0, SLOTS, 1 << 18):
        loc = torch.arange(at, min(SLOTS, at + (1 << 18)), **CUDA)
        x = torch.randn(len(loc), KV, D, **CUDA).bfloat16()
        native[part][loc] = x.to(torch.float8_e4m3fn); store_pruned_rows(x, loc, old[part]); new[part][loc] = even_rows(x)


def timed(run, repeat):
    for _ in range(3): run()
    found = []
    for _ in range(3):
        torch.cuda.synchronize(); begin = time.perf_counter()
        for _ in range(repeat): run()
        torch.cuda.synchronize(); found.append((time.perf_counter() - begin) / repeat * 1e3)
    return sorted(found)[1]


def select(rows, length):
    """512 blocks of 4 tokens a query, from as large a share of the context as chunks of this size used in the replay."""
    used = 0.17 if rows < 300 else 0.26 if rows < 800 else 0.39 if rows < 2000 else 0.9
    pool = torch.randperm(length // 4 - 1, **CUDA)[: max(512, int(used * length / 4))]
    blocks = torch.cat([pool[torch.rand(part, pool.numel(), **CUDA).topk(512, dim=1).indices] for part in [1024] * (rows // 1024) + [rows % 1024] * (rows % 1024 > 0)])
    return F.pad((blocks[..., None] * 4 + torch.arange(4, **CUDA)).flatten(1), (0, TOPK - 2048), value=-1).int()


def runs(count):
    """Pool slots in runs of 64, as pages come from the free list."""
    return (torch.randperm(SLOTS // 64 - 1, **CUDA)[: -(-count // 64), None] * 64 + torch.arange(64, **CUDA) + 1).flatten()[:count].int()


def ours(rows, q, table, index, cu_q, longest):
    slots = torch.empty_like(index)
    _resolve_prefill_slots[(longest, len(cu_q) - 1)](index, slots, cu_q, table, len(table), TOPK, index.stride(0), slots.stride(0), table.stride(0), BLOCK=triton.next_power_of_2(TOPK), num_warps=4)
    out = torch.empty_like(q)
    MODULES[128 if rows[0].shape[-1] == 160 else D].run(q, rows[0], rows[1], slots, out, SCALE)
    return out


def exact(rows, q, table, index, count):
    want = []
    for i in range(count):
        at = table[0][index[i][index[i] >= 0].long()].long(); k, v = rows(0, at), rows(1, at)
        for h in range(HEADS):
            want.append((k[:, h // 8] @ q[i, h].float() * SCALE).softmax(0) @ v[:, h // 8])
    return torch.stack(want).view(count, HEADS, D)


for batch, length, count in ((1, 183_000, 50), (1, 183_000, 100), (1, 183_000, 400), (4, 183_000, 400), (1, 183_000, 1200), (1, 183_000, 2000), (1, 183_000, 8192), (1, 40_000, 8192)):
    table = runs(batch * length).view(batch, length)
    q = torch.randn(batch * count, HEADS, D, dtype=torch.bfloat16, **CUDA)
    index = torch.cat([select(count, length) for _ in range(batch)])
    lens = torch.full((batch,), length, dtype=torch.int32, **CUDA)
    cu_q = torch.arange(batch + 1, dtype=torch.int32, **CUDA) * count
    reqs = torch.arange(batch, **CUDA)
    calls = dict(native=lambda: sparse_gqa_paged_prefill_triton(q, native[0], native[1], table, index, cu_q, lens, SCALE, max_q=count),
                 dense=lambda: ours(native, q, table, index, cu_q, count),
                 old=lambda: prefill_from_pruned(q, old[0], old[1], table, reqs, index, [count] * batch, [length] * batch, SCALE, sparse_gqa_fwd_interface_triton_ck),
                 new=lambda: ours(new, q, table, index, cu_q, count))
    row = [f"{key} {timed(run, 10 if count > 4000 else 30):.3f}" for key, run in calls.items()]
    off = lambda a, b: f"{((a.float() - b).norm() / b.norm()).item():.1e}"
    n = 8
    truth = exact(lambda part, at: native[part][at].float(), q, table, index, n)
    row.append(f"against exact arithmetic: native {off(calls['native']()[:n], truth)}, dense {off(calls['dense']()[:n], truth)}, new {off(calls['new']()[:n], exact(lambda part, at: dense_of(new[part][at]), q, table, index, n))}")
    print(f"  prefill {batch} x {count} of {length} | " + ", ".join(row), flush=True)
