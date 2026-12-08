# v0.5.22 cache microbenchmarks

Author: Winston Cai.

Run `benchmark/remnant/microbench.py` on an allocated SM90 GPU using the
source-matched CPU build. DeepSeek decode and post-compressor store accept
`--modes baseline,remnant` at all multiples of 64 from 64 through 448.
V4.1 baseline uses upstream's 584-byte H100 global-cache path. Remnant uses
FlashMLA to store or read packed pages. The V4 prefill suite compares complete
calls for baseline and the 192- and 256-coordinate Remnant profiles on
identical inputs. Each profile uses its own numerical reference. Pass
`--prefill-keep-counts 64,128,192` to time other packed widths in the same
call, and `--heads 16` for one TP4 rank; the timing judge accepts only the
default matrix. With fewer than 64 heads the baseline pads the query
to 64 inside the timed call, as serving does for the stock SM90 kernels, and
the packed reader runs the real head count. New prefill
records identify FlashMLA as the Remnant backend. Pass the CPU-built baseline
store binary with `--baseline-store-library` or set
`REMNANT_BASELINE_STORE_LIBRARY`.

`--prefill-reader expand` and `--decode-reader tensor` read the packed variants
with the tensor-core readers from the CPU-built library named by
`--packed-rows-library`. The decode reader launches at most 16 heads; for a
multiple of 16 the benchmark folds each group of 16 into the query axis, so
`--heads 64` compares both kernels without the stock kernel's head padding.
`--decode-row-formats packed,native` adds `native-rows`: the same tensor reader
over the stock FP8 C4 rows, which separates the reader's gain from the packed
format's.

`--decode-keep-counts 64,128,192` times the decode suite's packed mode once per
width in the same rounds, as `packed<count>`. `--decode-policies warm,rotating`
adds a rotating case beside each warm one. A decode step reads every other
layer between two reads of one layer, so the rows a serving read touches are
out of L2. A rotating case therefore replays one graph over byte copies of the
window and row buffers, enough for the smallest variant to walk 200 MB, four
times an H100's L2, and reports the time of one call. A replay's fixed cost
is spread over those calls, as in the write suite. A warm case replays one
call on fixed buffers and reads its rows from L2. `--round-order balanced`
gives each path each position of a round equally often and needs a round count
the paths divide. These options time outside the default matrix, which the
timing judge still requires unchanged.

`--suite rotation-store` times the writes of a rotation-mask layer. Its
compressed-row cases compare the baseline store, the top-magnitude 256 store
and the rotation writer at 64, 128 and 192 kept features. Its window cases
write one row per token into pages of 128 and compare the stock fused write
with the rotation layer's write. The mask is a synthetic near-orthogonal
rotation, and each path is checked against its Torch reference before timing.
In serving a layer's 1 MB encoder and decoder are out of L2 when it writes, so
a decode case replays 256 writes in one graph, each rotation write with its own
copy of the matrix, and reports the time of one write. A replay's fixed cost
is spread over those writes, so every path reads lower than in a replay of one
write. Rows and destinations are fixed, so they stay warm, as do all inputs of
a prefill case. The suite reports costs and has no timing judge. Its kernels
load through the JIT cache, so build them on CPU first and set
`SGLANG_CRASH_ON_JIT_COMPILE=1` on the GPU worker.

From this SGLang checkout run `python -m pytest -q test/registered/unit/test_glm5_mla_cache_format.py`
before compiling. Existing timing receipts retain their recorded mode names
and protocols. Git history at parent SGLang pin `6ba5517e` contains their
commands and matrices.

## GLM production C24 parity

The target is GLM-5.3-Flash prefill and decode throughput parity with untouched
SGLang v0.5.22 (`baa9befa3815`) on four H200s with TP4/EP4. Use 48 requests at
concurrency 24, with 131,072 input and 8,192 output tokens per request. Freeze
the prompt IDs, cache budget, KDA reservation, graph settings, and 2,048-token
prefill chunk size across both arms. Use 256 retained coordinates for Remnant.

The `glm-c24` suite compares complete Native and optimized Packed attention
on one H200 with 16 local heads. It runs Q2048 prefill at tail phase 0, B24
decode with 0 and 3 live tails, then Q8192 prefill at tail phase 0. Each shape
and tail pair runs warm then rotating, for eight cases over the historical
128K-prefix fixtures. Prefill tails cycle through 0–3 within each chunk.
GPU event timing includes query conversion, partial attention, and any
combine. Cache writes and index selection are outside the timed calls.

Use the prepared C24 image with the upstream source export and exact SM90a
artifacts bound in its build manifest. The maintained Modal runner checks
the artifacts and runs the focused numerical and graph probes before timing.

```bash
python benchmark/remnant/microbench.py --model-family glm53 --suite glm-c24 \
  --output /path/to/unique-run/timing --max-seconds 720
```

For serving acceptance, compare fresh paired runs and report prefill input
tokens/s, batch-24 decode output tokens/s, and end-to-end output tokens/s.
Require all 48 requests per arm to complete at the specified lengths. Repeat
the pair if run-to-run variation leaves parity unresolved. The single-GPU
measurements diagnose the kernel path. The four-GPU pair establishes serving
parity for this workload.

The candidate kernels also run in the focused graph regression in
`test/registered/attention/unittests/test_glm5_remnant.py` under
`test_c24_candidate_changing_input_graph`. Tile32 prefill uses the coalesced
loader from SGLang `d8bce2ff` and trims the empty tile suffix and singleton
combine from `53b3dcc2`. B24 decode uses the fused-query WGMMA partial and
combine from the measured `888d37af` revision. Both candidates use the
shared-cache branch's 256-coordinate representation and existing producer.
Serving dispatch uses its default reader until this port is qualified.

## GLM baseline and Remnant

`--model-family glm53 --suite glm-attention` selects protocol
`remnant-glm-attention-v2`. Both GLM suites use `--modes baseline,remnant`. The
baseline retains all 512 FP8 coordinates. Remnant reads 256 FP8 values plus
eight bitmap words. Both calls include query conversion, partial attention,
and combine. The `glm-upstream-decode` suite records the verified upstream
baseline source in its report.

The full matrix has 128 cases: heads16 then8; decode B1/8/16/24/32/64 then
prefill Q128/512/1536/4096/8192; tail phases0/3; warm/rotating buffers; independent
or shared prefill history. Decode histories are request-disjoint. Four-token
KPool groups and 256-token page offsets are preserved; 2,048 history entries
plus causal live tails are padded to2,112. The completed prefix is128K; phase0
starts at sequence length131076 and phase3 at131075, then prefill advances
contiguously. These lengths include the current query token.

One fixed seed20261024, 30 balanced paired rounds and >=100 calls/sample use
CUDA graphs for both phases. Rotation banks use the smallest distinct selected
Packed footprint exceeding twice measured device L2, with identical bank counts
in both modes. Fixture backing/inputs/graph liveness must remain under70% VRAM.
Warm is a buffer-reuse policy, not a promise that all data resides in L2.
Results are conditional synthetic measurements, not a model workload distribution.

CPU contracts live in the existing `test_microbench.py`; small GPU graph-owner
regressions live in the existing GLM integration tests. The dedicated GLM module
owns numerical fixtures/references, and `timing.py` is shared with DeepSeek.
The parent `benchmarks/microbench/glm53-flash-packed/README.md` owns authorization,
aggregate cost, gate identities and the canonical experiment ledger.

```bash
python benchmark/remnant/microbench.py --model-family glm53 --suite glm-attention \
  --output /path/to/unique-run/timing --max-seconds 850
```

Standalone CLI timing is diagnostic unless paired with the parent's sanitizer
qualification evidence. The maintained Modal entry point requires explicit
`--qualification-runs` covering all three sanitizer tools with matching runtime,
compiled kernels and dependencies. A per-tool validation run never represents
all-tool qualification. No output is overwritten and each completed case is
checkpointed. Missing coverage is incomplete; there is no required speedup.


GLM fixture initialization `selected-physical-union-v1` keeps full-size zeroed
backing banks and populates every distinct valid selected physical row once.
Baseline and Remnant share those raw latents. The fixture checks every written Remnant byte.
This changes setup cost and fixture hashes, not rotation footprints or timed calls.
`--resume <prior-timing.json>` accepts only a valid ordered prefix with identical
source/artifact identity, seed, rounds and per-case coverage. It discards only an
unfinished final case. A completed aggregate still requires every case in the
selected scope (128 for `all`, 48 for `decode`). Resume requires
`REMNANT_BUILD_MANIFEST_PATH` to the complete build manifest emitted by the
maintained parent CPU workflow. It verifies source/toolchain identity and recorded
binary/cache hashes on disk. Fresh standalone diagnostic runs may omit it;
they cannot resume without the verified build identity. Local source hashes also
cover the independent reference, RMSNorm, configuration, bitmap and statistics
modules. Derived case/aggregate statistics are recomputed from the raw samples.


Focused sanitizer bank probes use Q2/Q8, banks2/4, heads8/16 and explicitly
force splits 33 and 66. These use the same compiled partial and combine
specializations with representative launch grids. JUnit records the factory
arguments observed on each path and the actual two or four
warmup calls per mode. They retain every bank, independent references, alternating
and changing-input replay. Full Q128/Q512 numerical/ownership smoke stays intact;
the probes do not establish sanitizer coverage for those full allocation/grid
sizes. Measured captures keep the default ten warmups and the full128 matrix.


The maintained focused sanitizer probes now use Q2 for both head geometries,
with inner33/66 and banks2/4 unchanged. Their independent oracle executes the
same FP8-rounded/FP32 attention formula on CPU and returns BF16 to CUDA. Every
production CUDA path remains instrumented; no kernel filters apply. Unprofiled
full-size smoke verifies CPU/GPU oracle parity on actual inputs at unchanged
0.02 tolerances before these probes, while full-size/timing validation retains
its GPU oracle. JUnit records reference device and exact representative geometry.


### GLM implementation and artifact ownership

The serving startup contract requires resolved DSA prefill/decode dispatch with
TileLang implementations and BF16 model activations after dtype resolution
(including `auto`). Explicit dense attention overrides and resolved non-BF16
Remnant activations are rejected before pool allocation.

`python/sglang/benchmark/remnant/glm_artifacts.py` owns the SM90 factory, byte
probe and complete compile manifest, including verified generated source/host
hashes, cubin identity, launch ABI and shared-memory requirements. Manifest
schema 2 covers the 112 production Remnant partials and 16 baseline partials
at tile width 32, seven producer widths, and the existing wider-tile benchmark
cases. The upstream GLM control separately records hashes of its verified
source and TileLang artifacts. Inside the maintained Linux CUDA build
environment:

```bash
export TILELANG_CACHE_DIR=/cache/glm/tilelang
export REMNANT_GLM_COMPILE_MANIFEST=/cache/glm/manifest.json
python -m sglang.benchmark.remnant.glm_artifacts
```

The command requires explicit cache/output paths and defaults TileLang to SM90a.
The maintained CPU build additionally supplies its verified import-driver stubs
and pinned toolchain. Importing the artifact module itself needs no CUDA stack.
Focused partial-graph tests read the resulting manifest directly; no parent-side
metadata enrichment or imports from the parent repository are required.

CPU regression commands

```bash
python -m pytest -q test/registered/unit/test_glm5_mla_cache_format.py
python -m pytest -q benchmark/remnant/test_microbench.py -k 'not test_gpu'
```

The production integration test exercises the model producer, hybrid pool,
and prefill/decode methods. Its current revision requires H100 validation.
Historical Native/Direct results retain their protocol labels and source
identities. The v2 benchmark requires a v2 checkpoint to resume.


### Serving interface

SGLang v0.5.22 exposes `--kv-cache-format baseline|remnant`. Omission selects
upstream dispatch. All models accept `--kv-cache-keep-count` and
`--kv-cache-layer-keep-counts` for Remnant. The default is 256 and supported
counts are 64..448 in steps of 64. V4.1 baseline uses stock SM90 584-byte
global rows. GLM Remnant infers FP8 E4M3 and TileLang. Vision-capable GLM
checkpoints require `--language-model-only`. Remnant rejects HiCache.

`sanitize_rotation_kernels.py` launches every rotation-mask kernel once per
edge case, for compute-sanitizer. Under a sanitizer each Torch launch costs
about 0.3 s on an H100, so the rotation-mask tests, whose references run
hundreds of Torch ops, take minutes per case. The driver builds its inputs on
the CPU, copies them once and checks no values: the tests do that unsanitized.
Run it under each tool with `--kernel-name` limited to the packed-row and
rotation kernels.
