"""The Triton kernels of compressed rows compile for SM90. This needs no GPU.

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

INKLING2 = dict(HEADS=8, DIM=128, PAGE=128)
SIGNS = dict(S0=-1583884279, S1=-1501231726, S2=-1308252354, S3=548382569)
# name: (module, kernel, types of its arguments, compile-time arguments)
KERNELS = {
    "inkling2 int4 store": (
        "kvcache.inkling2_int4_rows",
        "_store_int4_vectors",
        ["*bf16", "*i64", "*i32", "*bf16", "i32", "i64", "i64"],
        dict(**INKLING2, **SIGNS, STEP=0.335, BLOCK_N=16),
    ),
    "inkling2 int4 unpack": (
        "kvcache.inkling2_int4_rows",
        "_unpack_int4_pages",
        ["*i32", "*bf16"] * 2 + ["*bf16", "*bf16", "*i32", "*i32", "i64"],
        dict(**INKLING2, BLOCK_N=32),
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
