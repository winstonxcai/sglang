"""Pinned, unedited upstream GLM attention baseline and CPU artifacts.

Author: Winston Cai.
Consumers: glm_attention fixtures and the maintained Modal CPU preparation.
This module changes no production dispatch and imports CUDA only when loading
or compiling the baseline inside the verified image.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

COMMIT = "baa9befa381511cd4d56f83980951e5a45fffc6d"
MODULE = "kernels/ops/attention/dsa/tilelang_kernel.py"
FILES = {
    MODULE: "3d288dc04676b304e1a4d1a44703a8281762ebe789ca7cdd745b0c80fcac591e",
    "kernels/ops/quantization/fp8_kernel.py": "f5b428f2cb51b7707b19dd7b55e9ef61818a5f99b1cb382cd5e811429dd46806",
    "srt/utils/__init__.py": "d4c887ce6d68fb14d2f870c50dabc621da1c67a85823e8c8cf704392865963c8",
    "srt/utils/common.py": "5423d1bb153e72852306934ab56ee0b3eccab8b3ec6395dc9da0fea79f7e74da",
}
SOURCE_ENV = "REMNANT_GLM_UPSTREAM_SOURCE"
COMPILE_SCHEMA_VERSION = 2
IMAGE_SOURCE = "/opt/remnant-glm-upstream-v0522"
C24_MANIFEST = "/opt/remnant-glm-c24-compile.json"
C24_KERNELS = {
    "native_decode_partial",
    "native_decode_combine",
    "native_prefill_partial",
    "native_prefill_combine",
    "packed_prefill_partial",
    "packed_decode_partial",
    "packed_decode_combine",
    "packed_store",
}


def identity() -> dict:
    return {"commit": COMMIT, "files": dict(FILES), "scope": "attention-module"}


def prepare_source(checkout: Path, destination: Path) -> dict:
    """Export exact Git blobs locally; the image needs neither Git nor network."""
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        data = subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{COMMIT}:python/sglang/{name}"],
            timeout=30,
        )
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"Pinned upstream source mismatch: {COMMIT}/{name}")
        if name == MODULE:
            (destination / "tilelang_kernel.py").write_bytes(data)
    (destination / "source.json").write_text(json.dumps(identity(), indent=2) + "\n")
    verify_source(destination, checkout / "python/sglang")
    return identity()


def verify_source(directory: Path, package: Path) -> dict:
    """Check source and shared helper bytes without importing Torch or CUDA."""
    if json.loads((directory / "source.json").read_text()) != identity():
        raise RuntimeError("Upstream baseline receipt changed")
    for name, expected in FILES.items():
        path = directory / "tilelang_kernel.py" if name == MODULE else package / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Upstream baseline/helper changed: {path}")
    return identity()


@cache
def load_baseline():
    """Load an independently named upstream module, separate from the fork baseline."""
    package = Path(__file__).resolve().parents[2]
    directory = Path(os.environ[SOURCE_ENV])
    verify_source(directory, package)
    path = directory / "tilelang_kernel.py"
    name = "_remnant_pristine_glm_tilelang_v0522"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        for helper, relative in (
            (module.is_fp8_fnuz, "kernels/ops/quantization/fp8_kernel.py"),
            (module.is_hip, "srt/utils/common.py"),
            (module.is_gfx95_supported, "srt/utils/common.py"),
        ):
            if (
                Path(inspect.getsourcefile(inspect.unwrap(helper))).resolve()
                != (package / relative).resolve()
            ):
                raise RuntimeError(f"Upstream helper import was redirected: {relative}")
        if (
            Path(inspect.getsourcefile(module.tilelang_sparse_fwd)).resolve()
            != path.resolve()
        ):
            raise RuntimeError("Upstream attention import was redirected")
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def precompile() -> dict:
    """Compile only heads16 decode partial/combine variants on CPU/SM90a."""
    from sglang.benchmark.remnant.glm_artifacts import bind_partial_launch_metadata

    required = ("TILELANG_CACHE_DIR", SOURCE_ENV)
    if any(not os.environ.get(name) for name in required):
        raise RuntimeError(f"Upstream CPU preparation requires {required}")
    os.environ.setdefault(
        "TILELANG_DEFAULT_TARGET", json.dumps({"kind": "cuda", "arch": "sm_90a"})
    )
    module = load_baseline()
    variants = []
    for inner in (1, 2):
        partial = module.sparse_mla_fwd_decode_partial_fp8(
            16,
            512,
            0,
            2112,
            sm_scale=256**-0.5,
            block_I=32,
            inner_iter=inner,
            threads=128,
        )
        variants.append(
            dict(
                heads=16,
                inner=inner,
                packed=False,
                block_i=32,
                source_sha256=hashlib.sha256(
                    partial.get_kernel_source().encode()
                ).hexdigest(),
            )
        )
        module.sparse_mla_fwd_decode_combine(
            16,
            512,
            (66 // inner) * 32,
            head_per_block=4,
            block_I=32,
            threads=128,
        )
    compiled = dict(
        schema_version=COMPILE_SCHEMA_VERSION,
        source=identity(),
        tilelang=variants,
        cache_files={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(os.environ["TILELANG_CACHE_DIR"]).rglob("*"))
            if path.is_file()
        },
    )
    bind_partial_launch_metadata(compiled)
    return compiled


def verify_compilation(compiled: dict) -> None:
    """Fail before timing on absent, changed or incomplete cached artifacts."""
    if compiled.get("schema_version") != COMPILE_SCHEMA_VERSION:
        raise RuntimeError("Unsupported upstream compilation schema")
    if compiled.get("source") != identity():
        raise RuntimeError("Upstream compiled source identity changed")
    variants = compiled.get("tilelang", [])
    if len(variants) != 2 or {
        (v["heads"], v["inner"], v["packed"], v["block_i"], v.get("keep_count"))
        for v in variants
    } != {(16, 1, False, 32, None), (16, 2, False, 32, None)}:
        raise RuntimeError("Missing upstream heads16 SM90 variants")
    artifacts = compiled.get("cache_files", {})
    for variant in variants:
        path, digest = variant.get("cubin_path"), variant.get("cubin_sha256")
        if (
            not isinstance(path, str)
            or not path
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or artifacts.get(path) != digest
        ):
            raise RuntimeError("Unbound upstream cubin")
    if not artifacts:
        raise RuntimeError("Missing upstream compiled artifacts")
    for name, expected in artifacts.items():
        path = Path(name)
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise RuntimeError(f"Upstream compiled artifact changed: {path}")


def _c24_kernels():
    """Use the same factories and specialization arguments as the timed calls."""
    from sglang.benchmark.remnant.glm_attention import COLUMNS, DIM, KEEP, SCALE
    from sglang.kernels.ops.attention.dsa.remnant import remnant_partial, remnant_store
    from sglang.kernels.ops.attention.dsa.remnant_wgmma import (
        glm_packed_decode_combine,
        glm_packed_wgmma_partial,
    )

    module = load_baseline()
    for stage, inner in (("decode", 2), ("prefill", 66)):
        yield f"native_{stage}_partial", module.sparse_mla_fwd_decode_partial_fp8(
            16, DIM, 0, COLUMNS, sm_scale=SCALE, block_I=32, inner_iter=inner, threads=128
        )
        yield f"native_{stage}_combine", module.sparse_mla_fwd_decode_combine(
            16, DIM, COLUMNS // inner, head_per_block=4, block_I=32, threads=128
        )
    yield "packed_prefill_partial", remnant_partial(
        16, COLUMNS, keep_count=KEEP, sm_scale=SCALE, inner_iter=66, fast_prefill=True
    )
    yield "packed_decode_partial", glm_packed_wgmma_partial(3, SCALE)
    yield "packed_decode_combine", glm_packed_decode_combine(16, DIM, 11, 512)
    yield "packed_store", remnant_store(KEEP)


def c24_exact_decode(q, values, bitmap, indices, sm_scale):
    """Call the verified B24 kernels with 22 or 23 real query rows, unpadded.

    The partial and combine accept a symbolic query count. Keep the candidate
    dispatch and its B24 guard intact while measuring smaller batches.
    """
    import torch

    from sglang.kernels.ops.attention.dsa.remnant_wgmma import (
        glm_packed_decode_combine,
        glm_packed_wgmma_partial,
    )

    partial = glm_packed_wgmma_partial(3, sm_scale)
    combine = glm_packed_decode_combine(16, 512, 11, 512)
    return combine(
        *partial(
            q.unsqueeze(0),
            values.view(torch.float8_e4m3fn)[None, :, None, :],
            bitmap,
            indices.unsqueeze(0),
        )
    )


def precompile_c24() -> dict:
    from sglang.benchmark.remnant.glm_artifacts import verified_sm90_cubin

    cache_dir = Path(os.environ["TILELANG_CACHE_DIR"])
    os.environ.setdefault(
        "TILELANG_DEFAULT_TARGET", json.dumps({"kind": "cuda", "arch": "sm_90a"})
    )
    kernels = dict(_c24_kernels())
    cubins = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in cache_dir.rglob("*.cubin")
    }
    records = {}
    for name, kernel in kernels.items():
        location = getattr(kernel, "_tilelang_cache_path", None)
        if not location:
            raise RuntimeError(f"Missing prepared TileLang cache entry for {name}")
        entry = Path(location)
        source = kernel.get_kernel_source()
        host = kernel.adapter.get_host_source()
        if (
            (entry / "device_kernel.cu").read_text() != source
            or not host
            or (entry / "host_kernel.cu").read_text() != host
        ):
            raise RuntimeError(f"C24 kernel sources differ from the cache for {name}")
        files = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                entry / "device_kernel.cu",
                entry / "host_kernel.cu",
                entry / "executable.so",
                verified_sm90_cubin(source, cubins),
            )
        }
        records[name] = dict(entry=str(entry), files=files)
    return dict(schema_version=1, target="sm_90a", source=identity(), kernels=records)


def verify_c24_files(compiled: dict) -> None:
    if (
        compiled.get("schema_version") != 1
        or compiled.get("target") != "sm_90a"
        or compiled.get("source") != identity()
        or set(compiled.get("kernels", {})) != C24_KERNELS
    ):
        raise RuntimeError("Missing C24 SM90a kernel manifest for the pristine baseline")
    for name, record in compiled["kernels"].items():
        entry = Path(record["entry"])
        files = record["files"]
        expected = {str(entry / file) for file in (
            "device_kernel.cu", "host_kernel.cu", "executable.so"
        )}
        if len(files) != 4 or not expected <= files.keys() or not next(
            iter(files.keys() - expected)
        ).endswith(".cubin"):
            raise RuntimeError(f"Incomplete C24 artifacts for {name}")
        for filename, digest in files.items():
            path = Path(filename)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"C24 artifact changed for {name}: {path}")


def verify_c24_compilation(compiled: dict) -> None:
    """Check the generated source and the library the worker actually loaded."""
    verify_c24_files(compiled)
    for name, kernel in _c24_kernels():
        record = compiled["kernels"][name]
        entry = Path(record["entry"])
        library = getattr(kernel.adapter, "libpath", None)
        source = hashlib.sha256(kernel.get_kernel_source().encode()).hexdigest()
        if (
            not library or Path(library) != entry / "executable.so"
            or source != record["files"][str(entry / "device_kernel.cu")]
        ):
            raise RuntimeError(f"C24 worker loaded an unexpected kernel for {name}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c24", action="store_true")
    args = parser.parse_args()
    record = precompile_c24() if args.c24 else precompile()
    path = C24_MANIFEST if args.c24 else "/opt/remnant-glm-upstream-compile.json"
    Path(path).write_text(json.dumps(record, indent=2) + "\n")
