"""The Triton kernels of pruned rows compile for SM90. This needs no GPU.

Their other tests run in Triton's interpreter where there is no GPU, and it accepts what the
compiler refuses, such as a plain module-level integer inside a kernel.

Author: Winston Cai.
"""

import os
import subprocess
import sys

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

QWEN4, INKLING2 = dict(HEADS=2, DIM=256), dict(HEADS=8, DIM=128, PAGE=128)
STORE = ["*u8", "i32", "i64", "i64"]  # cache, rows, strides
UNPACK = ["*i32", "*i32", "*bf16", "*bf16", "*i32", "*i32", "i64"]
CONTROL_UNPACK = ["*bf16"] * 2 + ["*i32"] * 3 + ["i64"]
CONTROL = dict(
    SK0=1024, SV0=1024, SW0=1024, SW1=128, SDK0=1024, SDV0=1024,
    HEADS=8, D=128, PAGE=128, WINDOW=-1, BY_HEAD=True,
)  # fmt: skip
# name: (module, kernel, types of its arguments, compile-time arguments)
KERNELS = {
    "qwen4 store": (
        "kvcache.qsa_pruned_rows",
        "_store_pruned_rows",
        ["*i16", "*u8", "*i64", *STORE, "i64", "i64"],
        dict(**QWEN4, KEEP=128, KEY_BITS=23, BLOCK_N=16),
    ),
    "inkling2 store": (
        "kvcache.inkling2_pruned_rows",
        "_store_pruned_vectors",
        ["*bf16", "*bf16", "*i64", *STORE],
        dict(**INKLING2, KEEP=64, ROTATED=False, BLOCK_N=16),
    ),
    "inkling2 rotated store": (
        "kvcache.inkling2_pruned_rows",
        "_store_pruned_vectors",
        ["*fp32", "*fp32", "*i64", *STORE],
        dict(**INKLING2, KEEP=64, ROTATED=True, BLOCK_N=16),
    ),
    "inkling2 unpack": (
        "kvcache.inkling2_pruned_rows",
        "_unpack_pruned_pages",
        UNPACK,
        dict(**INKLING2, KEEP=64, GROUPED=True, BLOCK_N=32),
    ),
    "inkling2 rotated unpack": (
        "kvcache.inkling2_pruned_rows",
        "_unpack_pruned_pages",
        UNPACK,
        dict(**INKLING2, KEEP=64, GROUPED=False, BLOCK_N=32),
    ),
    "inkling2 control store": (
        "kvcache.mxfp8_quant_store_kv",
        "_mxfp8_quant_store_qkv_kernel",
        ["*bf16"] * 3
        + ["*i64", "*fp8e4nv", "*u8"]
        + ["*fp8e4nv"] * 2
        + ["*u8"] * 2
        + ["i64"] * 6,
        dict(
            cache_stride=1024,
            sf_stride=4096,
            INTERLEAVED=True,
            NQ=0,
            NKV=8,
            D=128,
            PAGE=128,
            BY_HEAD=True,
        ),
    ),
    "inkling2 control unpack": (
        "kvcache.mxfp8_dequant_paged",
        "_dequant_pages",
        ["*fp8e4nv"] * 2 + ["*i32"] * 2 + CONTROL_UNPACK,
        dict(**CONTROL, BLOCK=64, WORDS=False),
    ),
    "inkling2 control matched unpack": (
        "kvcache.mxfp8_dequant_paged",
        "_dequant_pages",
        ["*i32"] * 4 + CONTROL_UNPACK,
        dict(**CONTROL, BLOCK=32, WORDS=True),
    ),
}


def _compile(name):
    import importlib

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource

    module, kernel, types, constants = KERNELS[name]
    fn = getattr(importlib.import_module(f"sglang.kernels.ops.{module}"), kernel)
    types = iter(types)
    signature = {
        arg: "constexpr" if arg in constants else next(types) for arg in fn.arg_names
    }
    source = ASTSource(fn=fn, signature=signature, constexprs=constants, attrs={})
    target = GPUTarget("cuda", 90, 64)
    assert triton.compile(source, target=target, options=dict(num_warps=4)).asm["cubin"]


@pytest.mark.parametrize("name", KERNELS)
def test_kernel_compiles(name):
    # In a process of its own: another test may have chosen the interpreter in this one.
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    run = subprocess.run(
        [sys.executable, __file__, name], env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr[-3000:]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in KERNELS:
        _compile(sys.argv[1])
    else:
        sys.exit(pytest.main([__file__]))
