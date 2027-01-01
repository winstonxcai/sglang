"""EXPERIMENT, not for serving: milliseconds of one Inkling 2 full-attention layer's decode read.

native: stock. control: native's 8-bit cache with our fast reader, which is the baseline. mustafar: today's pruned rows.
int3, int4: rotated vectors as 3- or 4-bit integers with one BF16 scale each, which takes rotating the queries and
the outputs along, and that is in the times. *_memory: the same memory traffic and nothing else.
Keys and values are different tensors: one tensor for both would halve the memory traffic.

Author: Winston Cai.
"""

import time

import torch

from sglang.kernels.jit.utils import load_jit
from sglang.kernels.ops.attention import (
    inkling2_decode_attention_sm90 as attn,
    inkling2_mxfp8_decode_sm90 as control,
    inkling2_pruned_decode_sm90 as pruned,
)
from sglang.kernels.ops.kvcache.inkling2_pruned_rows import store_pruned_vectors

HEADS, GROUP, D, PAGE, SCALE = 8, 3, 128, 128, 0.09
STEP = {3: 0.586, 4: 0.335}  # the best step for normally distributed values of variance 1
PRUNED = "inkling2/pruned_decode_sm90.cuh"


def rotation(device):
    """Signs, then Walsh-Hadamard: x @ rotation is the rotated x, and y @ rotation.T undoes it."""
    h = torch.ones(1, 1)
    while len(h) < D:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    signs = torch.randint(0, 2, (D,), generator=torch.Generator().manual_seed(0)) * 2.0 - 1
    return (signs[:, None] * h / D**0.5).to(device)


def quantize(y, bits):
    """Codes 0 .. 2 ** bits - 1 of rotated vectors, and a BF16 scale for each: (code - middle) * scale."""
    scale = (y.square().mean(-1, keepdim=True).sqrt() * STEP[bits]).clamp(min=1e-30).bfloat16()
    return (y / scale.float() + 2 ** (bits - 1)).floor().clamp(0, 2**bits - 1).to(torch.uint8), scale[..., 0]


def pack(codes, bits):
    """16 * bits bytes a vector; cut() in the kernel is the inverse."""
    c = codes.unflatten(-1, (4, 8, 4))  # [unit, n, byte]
    if bits == 4:
        words = [c[..., 2 * i, :] | c[..., 2 * i + 1, :] << 4 for i in range(4)]
    else:
        words = [c[..., 2 * i, :] | c[..., 2 * i + 1, :] << 3 for i in range(3)]
        words[0] = words[0] | (c[..., 6, :] & 3) << 6
        words[1] = words[1] | (c[..., 7, :] & 3) << 6
        words[2] = words[2] | (c[..., 6, :] >> 2) << 6 | (c[..., 7, :] >> 2) << 7
    return torch.stack(words, -2).flatten(-3)


def timed(run, repeat=30):
    for _ in range(3):
        run()
    found = []
    for _ in range(5):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(repeat):
            run()
        torch.cuda.synchronize()
        found.append((time.perf_counter() - begin) / repeat * 1e3)
    return sorted(found)[2]


def merge(o, m, l):
    w = (m - m.amax(0)).exp().double()
    return ((o * w[..., None]).sum(0) / (l * w).sum(0)[..., None])[:, 0]


def off(a, b):
    return f"{((a - b).norm() / b.norm()).item():.1e}"


def main():
    cuda = dict(device="cuda")
    turn = rotation("cuda")

    def rotated(bits, memory):
        args = f"{bits}, {HEADS}, {GROUP}, {'true' if memory else 'false'}"
        return load_jit("bench_inkling2_rotated", str(bits), str(int(memory)), cuda_files=[PRUNED, "inkling2/bench_rotated_decode.cuh"],
                        cuda_wrappers=[("run", f"inkling2_rotated_decode::run<{args}>")])  # fmt: skip

    modules = {(bits, memory): rotated(bits, memory) for bits in STEP for memory in (False, True)}
    fetch = load_jit("bench_inkling2_control_fetch", cuda_files=[PRUNED, "inkling2/bench_control_fetch.cuh"],
                     cuda_wrappers=[("run", f"inkling2_mxfp8_decode::run<{HEADS}, {GROUP}>")])  # fmt: skip
    own = control._module
    view = lambda x: x.view(-1, PAGE, HEADS, x.shape[-1])

    def store(x, bits):
        codes, scale = quantize(x.float() @ turn, bits)
        return pack(codes, bits), scale

    for count in (24, 8192):  # the new tokens of a decode step or a prefill chunk, keys and values
        x = torch.randn(2 * count, HEADS, D, **cuda).bfloat16()
        print(f"  write {count} tokens of a layer | " + ", ".join(f"int{bits} {timed(lambda: store(x, bits)):.3f}" for bits in STEP), flush=True)

    gen = torch.Generator().manual_seed(5)
    mixed = (torch.rand(16, generator=gen) * 240000 + 60000).int()
    mixed = (mixed * (16 * 150000 / mixed.sum())).int().tolist()
    cases = (("1 x 180000", [180000]), ("8 x 180000", [180000] * 8), ("16 x 150000", [150000] * 16),
             ("16 mixed, mean 150000", mixed), ("24 x 150000", [150000] * 24))  # fmt: skip
    for name, lens in cases:
        batch, pages = len(lens), -(-max(lens) // PAGE)
        slots = (1 + batch * pages) * PAGE
        table = (1 + torch.randperm(batch * pages, **cuda)).view(batch, pages).int()
        lengths = torch.tensor(lens, dtype=torch.int32, **cuda)
        q = torch.randn(batch, HEADS * GROUP, D, **cuda).bfloat16()
        bias = torch.randn(batch, HEADS * GROUP, 1024, **cuda).bfloat16()
        dense = [torch.empty(slots, HEADS, D, dtype=torch.float8_e4m3fn, **cuda) for _ in range(2)]
        kept = [torch.zeros(slots, HEADS, 80, dtype=torch.float8_e4m3fn, **cuda) for _ in range(2)]
        # Pages of [heads, slots, bytes], so that a head's rows lie side by side.
        rows = {bits: [torch.empty(slots // PAGE, HEADS, PAGE, 16 * bits, dtype=torch.uint8, **cuda) for _ in range(2)] for bits in STEP}
        scales = {bits: [torch.empty(slots // PAGE, HEADS, PAGE, dtype=torch.bfloat16, **cuda) for _ in range(2)] for bits in STEP}
        for part in range(2):
            for at in range(0, slots, 1 << 17):
                x = torch.randn(min(slots, at + (1 << 17)) - at, HEADS, D, **cuda).bfloat16()
                to, where = slice(at // PAGE, (at + len(x)) // PAGE), torch.arange(at, at + len(x), **cuda)
                dense[part][at : at + len(x)] = x.to(torch.float8_e4m3fn)
                store_pruned_vectors(x, where, kept[part])
                for bits in STEP:
                    codes, scale = store(x, bits)
                    rows[bits][part][to] = codes.view(-1, PAGE, HEADS, 16 * bits).transpose(1, 2)
                    scales[bits][part][to] = scale.view(-1, PAGE, HEADS).transpose(1, 2)
        powers = [torch.full((slots // PAGE, HEADS, 32, 4, 4), 127, dtype=torch.uint8, **cuda) for _ in range(2)]
        args = dict(q=q, page_table=table, rel_bias=bias, softmax_scale=SCALE)
        mx = dict(k_cache=view(dense[0]), v_cache=view(dense[1]), k_scale=powers[0], v_scale=powers[1])
        splits = pruned.split_count(batch * HEADS, pages * PAGE)

        def theirs(module=None):
            control._module = own if module is None else (lambda *a: module)
            return control.mxfp8_decode_partials(**mx, **args, lengths=lengths)

        def ours(bits, memory=False):
            turned = (q.float() @ turn).bfloat16()
            o = torch.empty(splits, batch, 1, HEADS * GROUP, D, **cuda)
            m = torch.empty(splits, batch, 1, HEADS * GROUP, **cuda)
            l = torch.empty_like(m)
            modules[bits, memory].run(turned, *rows[bits], *scales[bits], table, lengths, bias, o, m, l, SCALE)
            back = o[0] @ turn.T  # stands for the output's, after the splits are combined
            return o, m, l

        runs = dict(
            native=lambda: attn.decode_partials(**mx, **args, seqused_k=lengths),
            control=theirs,
            mustafar=lambda: pruned.pruned_decode_partials(k_cache=view(kept[0]), v_cache=view(kept[1]), **args, lengths=lengths),
            int3=lambda: ours(3),
            int4=lambda: ours(4),
            control_memory=lambda: theirs(fetch),
            int3_memory=lambda: ours(3, True),
            int4_memory=lambda: ours(4, True),
        )
        row = [f"{key} {timed(run):.3f}" for key, run in runs.items()]
        if batch == 1:
            # Against exact arithmetic on what each cache holds; native's is the original, as E4M3.
            at = (table[0].long()[:, None] * PAGE + torch.arange(PAGE, **cuda)).flatten()[: lens[0]]

            def exact(k, v, q):
                want = []
                for h in range(HEADS * GROUP):
                    s = k(h // GROUP) @ q[0, h].float() * SCALE
                    s[-1024:] += bias[0, h].float().flip(0)
                    want.append(s.softmax(0) @ v(h // GROUP))
                return torch.stack(want).double()

            def held(bits, part):
                def head(h):
                    raw = rows[bits][part][:, h].reshape(-1, 16 * bits)[at].int().view(-1, 4, bits, 4)
                    top = 2**bits - 1
                    c = [raw[:, :, i // 2] >> (bits * (i % 2)) & top for i in range(2 * bits)]
                    if bits == 3:
                        c += [raw[:, :, 0] >> 6 | (raw[:, :, 2] >> 4 & 4), raw[:, :, 1] >> 6 | (raw[:, :, 2] >> 5 & 4)]
                    return (torch.stack(c, 2).flatten(1).float() - top / 2) * scales[bits][part][:, h].reshape(-1)[at].float()[:, None]

                return head

            truth = exact(*(lambda h, x=x: x[at, h].float() for x in dense), q)
            row.append(f"control against exact {off(merge(*theirs())[0], truth)}")
            for bits in STEP:
                got = merge(*ours(bits))[0]
                row.append(f"int{bits} against exact on its own rows {off(got, exact(held(bits, 0), held(bits, 1), (q.float() @ turn).bfloat16()))}"
                           f", on the original ones {off(got @ turn.T.double(), truth)}")  # fmt: skip
        print(f"  {name:22s} | " + ", ".join(row), flush=True)
        del dense, kept, rows, scales, powers, args, mx, runs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
