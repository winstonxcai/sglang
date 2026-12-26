"""Pruned and rotated DeepSeek-V4-Flash caches in a running engine, without a checkpoint.

The engine serves the model's first six layers with random weights of ordinary size, so
attention depends on what the cache returns. Every case is compared with native on the
same weights. REMNANT_MASK_PROFILE names a trained profile to serve too; its accuracy
means nothing here, because its rotations were trained for the real weights.

Author: Winston Cai.
"""

import hashlib
import json
import math
import os
import tempfile
import unittest
import urllib.request
from pathlib import Path

import torch

import sglang as sgl
from sglang.srt.model_loader import loader
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=900, stage="nightly", runner_config="1-gpu-large")

CONFIG = (
    "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/raw/"
    "7872f01b1d1fe23eabc4c98b48bffcef5a386062/config.json"
)
LAYERS = 6  # 2 and 4 compress by 4, 3 and 5 by 128
RATIO_4_LAYERS = range(2, 43, 2)
# Shorter than the 128-token window, and past the 512 compressed rows the indexer picks.
PROMPT_LENGTHS = [7, 100, 900, 3000, 5000]
NEW_TOKENS = 48


def initialize_random_weights(model):
    """Unit-gain random weights; the stock dummy weights round to zero in FP8."""
    generator = torch.Generator(device="cuda")
    for name, param in model.state_dict().items():
        generator.manual_seed(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
        if ".experts." in name:  # MXFP4 codes, two a byte, with one-byte E8M0 scales
            data = param.data.view(torch.uint8)
            if "scale" in name:
                data.fill_(127 - 9)
            else:
                data.random_(0, 256, generator=generator)
        elif not param.is_floating_point():
            continue  # the hash router fills in its own table
        elif name.endswith("weight_scale_inv"):
            param.data.fill_(1.0)
        else:
            value = torch.empty(param.shape, dtype=torch.float32, device=param.device)
            if "norm" in name:
                value.uniform_(0.5, 1.5, generator=generator)
            elif param.ndim == 2 and "hc" not in name:
                bound = math.sqrt(3 / param.shape[1])
                value.uniform_(-bound, bound, generator=generator)
            else:
                value.uniform_(-1e-3, 1e-3, generator=generator)
            param.data.copy_(value.to(param.dtype))


# The engine spawns its scheduler, which imports this file again and is patched too.
loader.initialize_dummy_weights = initialize_random_weights


def write_profile(path, *, matching):
    """A random rotation for every layer. Without `matching`, rows are written in one
    basis and read in another."""
    torch.manual_seed(0)
    layers = {}
    for layer in RATIO_4_LAYERS:
        decoder, other = (torch.linalg.qr(torch.randn(448, 448))[0] for _ in range(2))
        layers[layer] = dict(
            keep_count=384,
            encoder=(decoder if matching else other).T.contiguous(),
            decoder=decoder.contiguous(),
            bias=torch.zeros(512),
        )
    torch.save({"format": "remnant-rotation-mask-v1", "layers": layers}, path)
    return profile_args(path)


def profile_args(path):
    return dict(
        kv_cache_format="remnant",
        kv_cache_mask_profile=str(path),
        kv_cache_mask_profile_sha256=hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest(),
    )


def token_logprobs(output, name):
    """The first prompt token has none, which reads as NaN; callers drop it."""
    return torch.tensor(
        [math.nan if e[0] is None else e[0] for e in output["meta_info"][name]]
    )


def serve(model_path, **cache):
    """Prompt logprobs of one engine, and how far its cached reads are from its prefill."""
    engine = sgl.Engine(
        model_path=model_path,
        load_format="dummy",
        skip_tokenizer_init=True,
        disable_flashinfer_autotune=True,
        mem_fraction_static=0.6,
        max_total_tokens=100_000,
        max_running_requests=8,
        context_length=16384,
        cuda_graph_max_bs_decode=8,
        random_seed=0,
        log_level="info",
        **cache,
    )
    try:
        generator = torch.Generator().manual_seed(1)
        prompts = [
            torch.randint(10, 100_000, (n,), generator=generator).tolist()
            for n in PROMPT_LENGTHS
        ]

        def score(rows, starts):
            outputs = engine.generate(
                input_ids=rows,
                sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True),
                return_logprob=[True] * len(rows),
                logprob_start_len=starts,
            )
            return [token_logprobs(o, "input_token_logprobs") for o in outputs]

        # First alone in the cache, then decoded together, then read back as one prompt.
        decoded = engine.generate(
            input_ids=prompts,
            sampling_params=dict(
                temperature=0, max_new_tokens=NEW_TOKENS, ignore_eos=True
            ),
            return_logprob=[True] * len(prompts),
        )
        in_decode = torch.cat(
            [token_logprobs(o, "output_token_logprobs") for o in decoded]
        )
        full = [p + o["output_ids"] for p, o in zip(prompts, decoded)]
        starts = [len(p) - 1 for p in prompts]
        cached = torch.cat([x[-NEW_TOKENS:] for x in score(full, starts)])
        engine.flush_cache()
        fresh = torch.cat([x[-NEW_TOKENS:] for x in score(full, starts)])
        prompt = torch.cat([x[1:] for x in score(prompts, [0] * len(prompts))])
    finally:
        engine.shutdown()
    result = dict(
        prompt=prompt,
        decode_vs_prefill=(in_decode - fresh).square().mean().sqrt().item(),
        cached_vs_prefill=(cached - fresh).square().mean().sqrt().item(),
    )
    for value in (prompt, in_decode, cached, fresh):
        assert value.isfinite().all(), cache
    return result


class TestRemnantServer(CustomTestCase):
    def test_cache_formats_against_native(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with urllib.request.urlopen(CONFIG, timeout=60) as response:
                config = json.load(response) | {"num_hidden_layers": LAYERS}
            (root / "config.json").write_text(json.dumps(config))
            os.environ["SGLANG_DSV4_FP4_EXPERTS"] = "1"  # no weights to detect it from
            os.environ["SGLANG_JIT_DEEPGEMM_PRECOMPILE"] = "0"  # compile what is used
            cases = {
                "native": {},
                "pruned": dict(kv_cache_format="remnant", kv_cache_keep_count=384),
                "rotated": write_profile(root / "rotated.pt", matching=True),
                "mismatched": write_profile(root / "mismatched.pt", matching=False),
            }
            if os.environ.get("REMNANT_MASK_PROFILE"):
                cases["trained"] = profile_args(os.environ["REMNANT_MASK_PROFILE"])
            results, error = {}, {}
            for name, cache in cases.items():
                r = results[name] = serve(directory, **cache)
                native = results["native"]["prompt"]
                error[name] = (r["prompt"] - native).norm() / (
                    native - native.mean()
                ).norm()
                print(
                    f"RESULT {name}: prompt error vs native {error[name]:.4f}, "
                    f"decode vs prefill {r['decode_vs_prefill']:.4f}, "
                    f"prefix cache vs prefill {r['cached_vs_prefill']:.4f}",
                    flush=True,
                )
        # A rotated row keeps as many values as a pruned one, so it loses about as much.
        self.assertGreater(error["pruned"], 0)
        self.assertLess(error["rotated"], 1.5 * error["pruned"])
        self.assertGreater(error["mismatched"], 1.5 * error["rotated"])


if __name__ == "__main__":
    unittest.main()
