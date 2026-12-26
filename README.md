# SGLang: Fast inference for LLMs and multimodal models

<p align="center" id="sglangtop">
<img src="https://raw.githubusercontent.com/sgl-project/sglang/main/assets/logo.png" alt="SGLang" width="400">
</p>

<p align="center">
  <a href="https://pypi.org/project/sglang/"><img src="https://img.shields.io/pypi/v/sglang?style=flat&amp;label=PyPI&amp;labelColor=555555&amp;color=orange" alt="PyPI version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat&amp;labelColor=555555" alt="License: Apache 2.0"></a>
  <a href="https://pypistats.org/packages/sglang"><img src="https://img.shields.io/pypi/dm/sglang?style=flat&amp;label=Downloads&amp;labelColor=555555&amp;color=blue" alt="PyPI downloads per month"></a>
</p>

<p align="center">
  <a href="https://docs.sglang.io/">Docs</a> |
  <a href="https://cookbook.sglang.io/">Cookbook</a> |
  <a href="https://www.sglang.io/">Website</a> |
  <a href="https://lmsys.org/blog/">Blog</a> |
  <a href="https://slack.sglang.io/">Slack</a>
</p>

SGLang is an open-source inference framework for large language, vision-language, and diffusion models, optimized for agentic workloads, large-scale serving, and RL rollouts. [SGLang Diffusion](https://docs.sglang.io/docs/sglang-diffusion) is its built-in image and video generation engine, included in this repository and the `sglang` Python package.

👋 Get started below, or meet the community at [SGLang Events](https://www.sglang.io/events), including meetups, developer meetings, workshops, and office hours.

## Pruned KV Cache: Kernel Test Results

This fork adds `--kv-cache-format mustafar` to SGLang v0.5.22. As in [Mustafar](https://arxiv.org/abs/2505.22913), it keeps the largest-magnitude values of each KV-cache row. `--kv-cache-survivors` sets how many of the 512 values stay: 256 by default, or any multiple of 64 from 64 to 448. Native's attention kernels run on the result. The tables below call these rows "pruned". For DeepSeek-V4-Flash, only the ratio-4 layers are pruned.

| Model | Native row | Pruned row |
| --- | --- | --- |
| DeepSeek-V4-Flash | 584 bytes | 328 bytes |
| DeepSeek-V4.1-Flash | 584 bytes | 328 bytes |
| GLM-5.3-Flash (FP8 cache) | 512 bytes | 320 bytes |

The pruned sizes are for 256 survivors. Each step of 64 changes a row by 64 bytes, so at 448 a GLM row is as large as native's.

The fork also has our own method, Attune, on the same three models. The tables below call its rows "rotated". It multiplies each row by a trained rotation and keeps 128 values (200 bytes a row). Window rows are rotated too, but keep all their values. To serve it, use `--kv-cache-format attune` with `--kv-cache-mask-profile` (the file of trained rotations, which also sets how many values each layer keeps) and `--kv-cache-mask-profile-sha256`. One H200 has served the first six layers this way with random model weights (`test/registered/e2e/dsv4/test_remnant_server.py`); the full model has not been run on this code. The V4.1 and GLM versions have only CPU tests, and no trained rotations exist for those models yet. On GLM the rows have no RoPE part, so the rotation covers all 512 values and a row takes 192 bytes. The kernel tests below also use a random rotation.

The results below are from one H200 on December 26, 2026, at commit `081d0e6`. These are kernel tests: no model weights were loaded.

### Correctness

All 193 tests pass. Pruned groups run with 64, 128, 192, 256 and 384 values kept, and rotated rows with 64, 128 and 192. The tests now also cover 448, which has not been run on a GPU yet.

| Model | What is checked | Tests passed |
| --- | --- | --- |
| DeepSeek-V4-Flash | Stored and unpacked rows match native's own store within rounding | 40 of 40 |
| DeepSeek-V4-Flash | Native attention over unpacked rows, prefill and decode | 5 of 5 |
| DeepSeek-V4-Flash, rotated | Stored rows match a reference within rounding | 54 of 54 |
| DeepSeek-V4-Flash, rotated | Stored window rows match a reference within rounding | 6 of 6 |
| DeepSeek-V4-Flash, rotated | Native attention over unpacked and window rows, prefill and decode | 3 of 3 |
| DeepSeek-V4.1-Flash | Stored and unpacked rows match a reference exactly | 50 of 50 |
| DeepSeek-V4.1-Flash | Native attention over unpacked rows, prefill and decode | 5 of 5 |
| GLM-5.3-Flash | Stored rows, and attention equal to native's on the same pruned values | 30 of 30 |

### Speed

Median time per call in microseconds. Pruned rows keep 256 values unless a column says 128. Rotated rows keep 128.

**Store.** Pruned rows take longer because the kernel finds each row's largest values. Rotated rows also need a 448 x 448 matrix multiply.

| Rows | V4 native | V4 pruned | V4 rotated | V4.1 native | V4.1 pruned | GLM native | GLM pruned |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1.3 | 5.8 | 5.5 | | | | |
| 64 | 1.3 | 5.9 | 6.4 | 0.9 | 4.1 | 3.5 | 4.3 |
| 1,024 | 2.7 | 23.1 | 52.5 | 2.0 | 13.5 | 5.2 | 13.9 |
| 8,192 | 15.1 | 161.7 | 281.3 | 10.9 | 91.2 | 19.5 | 92.5 |

**V4 window store.** Only the rotated method changes this step.

| Rows | Native | Rotated |
| ---: | ---: | ---: |
| 32 | 1.1 | 4.4 |
| 64 | 1.1 | 5.3 |
| 1,024 | 2.4 | 32.6 |
| 8,192 | 13.0 | 126.7 |

**Prefill unpack.** Pruned rows are faster to unpack than native's. The 128 columns also apply to rotated rows, which the same kernel reads.

| Rows | V4 native | V4 pruned | V4 pruned, 128 | V4.1 native | V4.1 pruned | V4.1 pruned, 128 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 9.6 | 6.9 | 8.0 | 9.6 | 6.3 | 6.2 |
| 16,384 | 31.0 | 20.8 | 23.9 | 30.9 | 18.2 | 18.0 |
| 65,536 | 107.6 | 71.8 | 80.4 | 107.6 | 61.8 | 60.7 |

**Decode.** V4 and V4.1 unpack the selected rows before native attention runs. Native reads its cache in place, so that step is extra on every pruned layer. GLM attention reads pruned rows directly.

| Batch | V4 unpack (extra) | V4 unpack, 128 (extra) | V4.1 unpack (extra) | V4.1 unpack, 128 (extra) | GLM attention, native | GLM attention, pruned |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.5 | 7.5 | 7.2 | 7.2 | 19.3 | 19.6 |
| 16 | 9.9 | 9.7 | 9.3 | 8.7 | 36.1 | 36.4 |
| 32 | 12.2 | 11.8 | 11.2 | 10.4 | 61.9 | 62.1 |
| 64 | 15.9 | 15.3 | 14.6 | 13.7 | 116.3 | 120.0 |

To repeat them on an SM90 GPU, run the [tests](test/registered/attention/unittests/test_remnant_rows.py) and the [benchmark](test/registered/kernels/benchmark/attention/bench_remnant_rows.py):

```bash
python -m pytest test/registered/attention/unittests/test_remnant_rows.py
python test/registered/kernels/benchmark/attention/bench_remnant_rows.py
```

## Get Started

Pull the Docker image, which includes SGLang and its dependencies:

```bash
docker pull lmsysorg/sglang:latest
```

Alternatively, install SGLang in an activated Python environment with uv:

```bash
uv pip install --prerelease=allow sglang
```

Next, launch your model:

- [Quickstart](https://docs.sglang.io/docs/get-started/quickstart): Run your first model and send a request.
- [Cookbook](https://cookbook.sglang.io/): Choose your model and hardware to get a ready-to-run launch command.

## Supported Hardware

SGLang supports a wide range of GPUs, TPUs, NPUs, CPUs, and Apple Silicon platforms.

| Platform | Representative hardware |
| --- | --- |
| [NVIDIA](https://docs.sglang.io/docs/hardware-platforms/nvidia-gpus) | B200/B300/GB200/GB300; H100/H200/H800/H20; A100; RTX 30/40/50 series, RTX 6000 Ada / PRO 6000; DGX Spark, Jetson Orin |
| [AMD](https://docs.sglang.io/docs/hardware-platforms/amd_gpu) | Instinct MI300X, MI325X, MI350X, MI355X |
| [Google TPU](https://docs.sglang.io/docs/hardware-platforms/tpu) | v6e, v7; [SGL-JAX](https://github.com/sgl-project/sglang-jax) / [SGL-torchtpu](https://lmsys.org/blog/2026-07-30-sglang-google-tpu/) |
| Intel ([GPU](https://docs.sglang.io/docs/hardware-platforms/xpu) / [CPU](https://docs.sglang.io/docs/hardware-platforms/cpu_server)) | Arc / Arc Pro B-Series GPUs, Xeon CPUs |
| [Apple Silicon](https://docs.sglang.io/docs/hardware-platforms/apple_metal) | Macs via Metal / MLX |
| [Huawei Ascend](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation) | A2, A3, 950PR/DT NPUs |
| [Moore Threads](https://docs.sglang.io/docs/hardware-platforms/mthreads_gpu) | MTT S5000 GPUs |

Integrations in progress: AWS Trainium, [Alibaba T-Head PPU](https://github.com/sgl-project/sglang/issues/37519), [Cambricon MLU](https://github.com/sgl-project/sglang/pull/26898), Qualcomm QAIC, MetaX, Hygon HCU/DCU, Iluvatar CoreX, and more.

See the [Cookbook](https://cookbook.sglang.io/) and platform guides for model compatibility and setup.

## SGL Ecosystem

| Area | Projects | Purpose |
| --- | --- | --- |
| Diffusion | [SGLang Diffusion](https://docs.sglang.io/docs/sglang-diffusion/installation) | Built into SGLang for image and video generation with diffusion models. |
| Audio | [SGLang Omni](https://github.com/sgl-project/sglang-omni) | Audio model serving for text-to-speech (TTS) and automatic speech recognition (ASR). |
| Speculative Decoding | [SpecForge](https://github.com/sgl-project/SpecForge) | Train draft models for speculative decoding and deploy them with SGLang. |
| RL and Post-Training | [Miles](https://github.com/radixark/miles), [slime](https://github.com/THUDM/slime), [AReaL](https://github.com/inclusionAI/AReaL), [Tunix](https://github.com/google/tunix), [verl](https://github.com/volcengine/verl) | Training frameworks that integrate SGLang for rollout generation. |
| Deployment and Orchestration | [SMG](https://github.com/smg-project/smg), [RBG](https://github.com/sgl-project/rbg), [llm-d](https://llm-d.ai/docs/dev/operations/disaggregation/sglang), [Ray Serve](https://docs.ray.io/en/latest/serve/llm/user-guides/sglang.html), [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/backends/sg-lang/reference-guide) | Deploy and scale SGLang inference services with routing, load balancing, and cluster orchestration. |
| Education | [Mini-SGLang](https://github.com/sgl-project/mini-sglang), [zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang), [DeepLearning.AI course](https://www.deeplearning.ai/short-courses/efficient-inference-with-sglang-text-and-image-generation/) | Learn inference engine design and efficient text and image generation through code and hands-on courses. |

## Development and Contributing

Contributions are welcome, from bug fixes and documentation to model support and performance improvements.

### Development setup

Start from the `lmsysorg/sglang:dev` Docker image, which provides development tools and most dependencies. Clone or mount your SGLang checkout inside the container, then install it in editable mode from the repository root so tests use your local Python changes:

```bash
pip install -e "python"
```

In an activated virtual environment, you can use `uv pip install --prerelease=allow -e "python"` instead. See the [development guide](https://docs.sglang.io/docs/developer_guide/development_guide_using_docker) for container setup and testing.

### Contribute

1. Fork the repository and create a branch for your changes. For larger changes, discuss your proposal in a [GitHub issue](https://github.com/sgl-project/sglang/issues) or on [Slack](https://slack.sglang.io/).
2. Make your changes, run the relevant tests, and add regression coverage for fixes or new behavior. Run `pre-commit run --all-files` before submitting.
3. Open a pull request describing the change and how you tested it. Include benchmarks or accuracy evaluations when relevant.

See the [contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide) for formatting, testing, and pull request instructions. Documentation contributors can start with the [docs guide](docs/README.md).

## Community and Sponsorship

SGLang is hosted by [LMSYS](https://lmsys.org/about/), a non-profit open-source organization.

- **Community discussions:** Join [Slack](https://slack.sglang.io/) for technical questions and development discussions.
- **Events:** Find meetups, workshops, and office hours on [SGLang Events](https://www.sglang.io/events).
- **Updates:** Follow [X](https://x.com/lmsysorg) and [LinkedIn](https://www.linkedin.com/company/sgl-project/) for project updates, and the [LMSYS Blog](https://lmsys.org/blog/) for release announcements and technical articles.
- **Project resources:** Explore the [documentation](https://docs.sglang.io/), [Cookbook](https://cookbook.sglang.io/), [roadmap](https://roadmap.sglang.io/), [release notes](https://github.com/sgl-project/sglang/releases), [issue tracker](https://github.com/sgl-project/sglang/issues), and [contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide).
- **Contact Us:** For enterprise adoption and deployment, technical consulting, sponsorship, or partnership inquiries, please contact [sglang@lmsys.org](mailto:sglang@lmsys.org).
- **Contributor sponsorship:** Long-term active SGLang contributors are eligible for coding agent sponsorship, including Cursor, Claude Code, or OpenAI Codex. To apply, email [sglang@lmsys.org](mailto:sglang@lmsys.org) with links to your key commits or pull requests.

## Trusted by Industry and Research

SGLang serves production workloads across AI labs, cloud platforms, enterprises, and universities.

<img src="https://raw.githubusercontent.com/sgl-project/sgl-learning-materials/refs/heads/main/slides/adoption.png" alt="Organizations adopting SGLang" width="800">

## Acknowledgment
We learned the design and reused code from the following projects: [Guidance](https://github.com/guidance-ai/guidance), [vLLM](https://github.com/vllm-project/vllm), [LightLLM](https://github.com/ModelTC/lightllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [Outlines](https://github.com/outlines-dev/outlines), and [LMQL](https://github.com/eth-sri/lmql).
