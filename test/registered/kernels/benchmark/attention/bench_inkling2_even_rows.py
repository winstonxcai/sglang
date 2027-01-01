"""Milliseconds of one Inkling 2 full-attention layer's decode read. native: stock. control: native's cache with our reader. old: Mustafar 256 today.
exact: the same rows, two small savings. new: rows that keep 8 of every 16 coordinates, so the reader doesn't count. *_fetch: the memory traffic alone."""
import time, torch
from sglang.kernels.jit.utils import load_jit
from sglang.kernels.ops.attention import inkling2_decode_attention_sm90 as attn, inkling2_pruned_decode_sm90 as pruned, inkling2_mxfp8_decode_sm90 as control
from sglang.kernels.ops.kvcache.inkling2_pruned_rows import store_pruned_vectors
HEADS, GROUP, D, PAGE = 8, 3, 128, 128
CUDA = dict(device="cuda")
OLD = "inkling2/pruned_decode_sm90.cuh"
MODULES = {name: load_jit(f"bench_{name}", cuda_files=[f"inkling2/bench_{name}.cuh"], cuda_wrappers=[("run", f"inkling2_pruned_decode::run<64, {HEADS}, {GROUP}>")]) for name in ("exact", "new", "new_fetch")}
CONTROLS = {name: load_jit(f"bench_{name}", cuda_files=[OLD, f"inkling2/bench_{name}.cuh"], cuda_wrappers=[("run", f"inkling2_mxfp8_decode::run<{HEADS}, {GROUP}>")]) for name in ("control", "control_fetch")}
own = pruned._module, control._module
ORDER = torch.arange(D).view(16, 8).T.flatten().cuda()  # a group of 16 has every eighth coordinate


def store_even(x, at, cache):
    """8 of every 16 coordinates: bitmap, then codes, in the stored order. `at` are whole pages."""
    y = x[..., ORDER].unflatten(-1, (8, 16))
    index = y.float().abs().topk(8, -1).indices.sort(-1).values
    codes = y.gather(-1, index).to(torch.float8_e4m3fn).view(torch.uint8).flatten(-2)
    bits = torch.zeros_like(y, dtype=torch.int32).scatter_(-1, index, 1).flatten(-2).unflatten(-1, (16, 8))
    rows = torch.cat([(bits << torch.arange(8, **CUDA)).sum(-1).to(torch.uint8), codes], -1)
    cache.view(torch.uint8).view(-1, HEADS, PAGE, 80)[at // PAGE:(at + len(x)) // PAGE] = rows.view(-1, PAGE, HEADS, 80).transpose(1, 2)


def dense_of(cache, n, order):
    """FP32 [n, HEADS, 128] of the first n slots."""
    raw = cache.view(torch.uint8).view(-1, HEADS, PAGE, 80)[:n // PAGE].transpose(1, 2).flatten(0, 1)
    dims = torch.arange(D, **CUDA); mask = (raw[..., dims // 8] >> (dims % 8) & 1).bool()
    y = torch.where(mask, raw[..., 16:].gather(-1, (mask.cumsum(-1) - 1).clamp(0, 63)).view(torch.float8_e4m3fn).float(), 0.0)
    out = torch.empty_like(y); out[..., order] = y
    return out


def timed(run, repeat=30):
    for _ in range(3): run()
    found = []
    for _ in range(3):
        torch.cuda.synchronize(); begin = time.perf_counter()
        for _ in range(repeat): run()
        torch.cuda.synchronize(); found.append((time.perf_counter() - begin) / repeat * 1e3)
    return sorted(found)[1]


def merge(o, m, l):
    w = (m - m.amax(0)).exp().double(); return ((o * w[..., None]).sum(0) / (l * w).sum(0)[..., None])[:, 0]


gen = torch.Generator().manual_seed(5)
mixed = (torch.rand(16, generator=gen) * 240000 + 60000).int(); mixed = (mixed * (16 * 150000 / mixed.sum())).int().tolist()
for name, lens in (("1 x 180000", [180000]), ("4 x 180000", [180000] * 4), ("8 x 180000", [180000] * 8), ("16 x 150000", [150000] * 16), ("16 mixed, mean 150000", mixed), ("24 x 150000", [150000] * 24)):
    batch, pages = len(lens), -(-max(lens) // PAGE); slots = (1 + batch * pages) * PAGE
    table = (1 + torch.randperm(batch * pages, **CUDA)).view(batch, pages).int()
    lengths = torch.tensor(lens, dtype=torch.int32, **CUDA)
    q = torch.randn(batch, HEADS * GROUP, D, **CUDA).bfloat16(); bias = torch.randn(batch, HEADS * GROUP, 1024, **CUDA).bfloat16()
    view = lambda x: x.view(-1, PAGE, HEADS, x.shape[-1])
    dense = [torch.empty(slots, HEADS, D, dtype=torch.float8_e4m3fn, **CUDA) for _ in range(2)]
    packed, even = ([torch.zeros(slots, HEADS, 80, dtype=torch.float8_e4m3fn, **CUDA) for _ in range(2)] for _ in range(2))
    for part, at in [(part, at) for part in range(2) for at in range(0, slots, 1 << 18)]:
        x = torch.randn(min(slots, at + (1 << 18)) - at, HEADS, D, **CUDA).bfloat16()
        dense[part][at:at + len(x)] = x.to(torch.float8_e4m3fn); store_pruned_vectors(x, torch.arange(at, at + len(x), **CUDA), packed[part]); store_even(x, at, even[part])
    scale = [torch.randint(124, 129, (slots // PAGE, HEADS, 32, 4, 4), dtype=torch.uint8, **CUDA) for _ in range(2)]
    args = dict(q=q, page_table=table, rel_bias=bias, softmax_scale=0.09); mx = dict(k_cache=view(dense[0]), v_cache=view(dense[1]), k_scale=scale[0], v_scale=scale[1])

    def ours(rows, module=None):
        pruned._module = own[0] if module is None else (lambda *a: MODULES[module])
        return pruned.pruned_decode_partials(k_cache=view(rows[0]), v_cache=view(rows[1]), **args, lengths=lengths)

    def theirs(module=None):
        control._module = own[1] if module is None else (lambda *a: CONTROLS[module])
        return control.mxfp8_decode_partials(**mx, **args, lengths=lengths)

    runs = dict(native=lambda: attn.decode_partials(**mx, **args, seqused_k=lengths), control=theirs, control2=lambda: theirs("control"), old=lambda: ours(packed), exact=lambda: ours(packed, "exact"), new=lambda: ours(even, "new"),
                new_fetch=lambda: ours(even, "new_fetch"), control_fetch=lambda: theirs("control_fetch"))
    row = [f"{key} {timed(run):.3f}" for key, run in runs.items()]
    off = lambda a, b: f"{((a - b).norm() / b.norm()).item():.1e}"
    row.append(f"control2 against control {off(merge(*theirs('control')), merge(*theirs()))}, exact against old {off(merge(*ours(packed, 'exact')), merge(*ours(packed)))}")
    if batch == 1:
        n = pages * PAGE; read = (table[0].long()[:, None] * PAGE + torch.arange(PAGE, **CUDA)).flatten()[:lens[0]]
        for label, rows, order, module in (("old", packed, torch.arange(D, **CUDA), None), ("new", even, ORDER, "new")):
            k, v = (dense_of(x, slots, order)[read] for x in rows); want = []
            for h in range(HEADS * GROUP):
                s = k[:, h // GROUP] @ q[0, h].float() * 0.09; s[-1024:] += bias[0, h].float().flip(0); want.append(s.softmax(0) @ v[:, h // GROUP])
            row.append(f"{label} against exact arithmetic {off(merge(*ours(rows, module))[0], torch.stack(want).double())}")
    print(f"  {name:22s} | " + ", ".join(row), flush=True)
    del packed, even, dense, scale, args, mx, runs; torch.cuda.empty_cache()
