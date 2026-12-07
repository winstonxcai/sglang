"""CPU fixtures for the capture fork. Run with pytest and CPU PyTorch.

Author: Winston Cai.
"""

import importlib.util
import json
import struct
import sys
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# The observer has no serving dependencies. Load this checkout directly so the
# CPU suite also runs on machines without SGLang's CUDA extension packages.
SOURCE = Path(__file__).resolve().parents[2] / "python/sglang/srt/latent_capture.py"
spec = importlib.util.spec_from_file_location("fork_native_latent_capture", SOURCE)
capture = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = capture
spec.loader.exec_module(capture)

LAYOUTS = [
    ("dsv4", 4, 1),
    ("dsv4", 8, 1),
    ("dsv41", 4, 4),
    ("dsv41", 8, 8),
    ("glm53", 4, 4),
    ("glm53", 8, 8),
]
DSA = list(range(3, 44, 4))


def config(family):
    # Decoder portions of the pinned 0731, 1017 and 5.3 configs, including
    # the extra DeepSeek schedule entries belonging to MTP.
    if family == "dsv4":
        options = dict(
            model_type="deepseek_v4",
            num_hidden_layers=43,
            compress_ratios=[0, 0] + [4, 128] * 20 + [4, 0, 0, 0],
        )
    elif family == "dsv41":
        options = dict(
            model_type="deepseek_v41",
            num_hidden_layers=40,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
            kv_source_layer_ids=[2, 8, 14, 20],
            index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        )
    else:
        options = dict(
            model_type="glm5_next_text",
            full_attention_layer_ids=DSA,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            indexer_types=["full"] * 45,
        )
    return SimpleNamespace(num_attention_heads=64, **options)


def expected_readers(family):
    # Explicit checkpoint intervals, independent of the runtime source walk.
    if family == "dsv4":
        return {i: (4, i, i) for i in range(2, 43, 2)}
    if family == "glm53":
        return {i: (1, i, i) for i in DSA}
    readers = {}
    for owner in (2, 8, 14):
        for i in range(owner, owner + 6):
            readers[i] = (2, owner, owner)
    for index in (20, 24, 28, 32, 36):
        for i in range(index, index + 4):
            readers[i] = (1, 20, index)
    return readers


def parallel(tp, ep, rank):
    return SimpleNamespace(
        attn_tp_size=tp,
        moe_ep_size=ep,
        attn_tp_rank=rank,
        tp_size=tp,
        tp_rank=rank,
        pp_size=1,
        attn_dcp_size=1,
    )


@pytest.fixture(autouse=True)
def native(monkeypatch, tmp_path):
    monkeypatch.setattr(capture, "_ROOT", str(tmp_path))
    monkeypatch.setattr(capture, "_NATIVE", True)
    monkeypatch.setattr(capture, "_PREFIX", False)
    monkeypatch.setattr(capture, "_CAPTURE", None)
    monkeypatch.setenv("REMNANT_NATIVE_CAPTURE_CONCURRENCY", "2")
    monkeypatch.setenv("REMNANT_NATIVE_CAPTURE_CONTEXT", "512")
    monkeypatch.delenv("REMNANT_NATIVE_CAPTURE_AUDIT", raising=False)


def make_observer(monkeypatch, family, tp, ep, rank):
    monkeypatch.setenv("REMNANT_NATIVE_CAPTURE_MODEL", family)
    ob = capture.Observer(parallel(tp, ep, rank))
    ob.configure(
        config(family),
        skips_index=lambda cfg, layer: cfg.indexer_types[layer] == "shared",
    )
    return ob


def batch(rid, positions, *, decode=False):
    return SimpleNamespace(
        rids=[rid],
        positions=positions,
        req_pool_indices=torch.tensor([1]),
        extend_seq_lens_cpu=[len(positions)],
        extend_prefix_lens_cpu=[int(positions[0])],
        forward_mode=SimpleNamespace(
            is_decode=lambda: decode, is_extend=lambda: not decode, is_mixed=lambda: False
        ),
    )


def producer(starts, layer, dtype):
    # Both columns and group starts matter. Values remain distinguishable in BF16.
    return ((starts[:, None] * 3 + torch.arange(512) + layer) % 127).to(dtype)


def write(ob, batch, owner, ratio, full_slots, freqs):
    pos = batch.positions
    slots = full_slots[pos] // ratio
    if hasattr(batch, "real_tokens"):
        slots[batch.real_tokens:] = 0
    weight = torch.ones(512)
    if ob.family == "dsv4":
        # v2 ABI uses a packed, possibly reordered compression plan on extend
        # and one DecodePlan per sequence on decode.
        decode = batch.forward_mode.is_decode()
        source = (
            list(range(len(pos))) if decode else list(reversed(torch.where(pos % 4 == 3)[0].tolist()))
        )
        words = [
            struct.pack("<Iiii", int(pos[i]) + 1, 42 if decode else (6 << 16) | i, 8, 1)
            for i in source
        ]
        if not decode:
            words.append(struct.pack("<iiii", -1, 0, -1, -1))
        plan = SimplePlan(
            torch.tensor([list(w) for w in words], dtype=torch.uint8), decode
        )
        starts = torch.tensor(
            [int(pos[i]) - 3 for i in source] + ([] if decode else [0])
        )
        ob.store(
            "dsv4",
            owner,
            batch,
            producer(starts, owner, torch.float32),
            slots,
            weight,
            1e-6,
            plan,
            freqs,
        )
    elif ob.family == "dsv41":
        starts = pos - pos % ratio
        pooled = producer(
            starts, owner, torch.float32 if ratio == 2 else torch.bfloat16
        )
        # The native fallback sends incomplete pairs to the dummy slot.
        slots = slots.masked_fill(pos % ratio != ratio - 1, 0)
        norm = SimpleNamespace(weight=weight.bfloat16(), eps=1e-6)
        layer = SimpleNamespace(
            layer_id=owner,
            compress_ratio=ratio,
            freqs_cis=freqs,
            compressor=SimpleNamespace(norm=norm),
        )
        ob.store_v41(layer, pooled, pooled.bfloat16() + 1, slots, starts, 256 // ratio)
    else:
        ob.store(
            "glm53",
            owner,
            batch,
            producer(pos, owner, torch.bfloat16),
            slots,
            weight.bfloat16(),
            1e-6,
        )


class SimplePlan(tuple):
    def __new__(cls, words, decode):
        obj = super().__new__(cls, (4, words))
        obj.is_decode = decode
        return obj


def byte_rows(slots, width, salt):
    return ((slots[:, None] * 7 + torch.arange(width) * 3 + salt) % 251).byte()


def native_cache(page_size, salt):
    # Encode the 576-byte payload and eight scale/pad bytes independently into
    # separate page regions. Preserve the stride of the padded backing pool.
    records = byte_rows(torch.arange(4 * page_size), 584, salt).view(4, page_size, 584)
    storage = torch.full((4, page_size * 584 + 32), 253, dtype=torch.uint8)
    storage[:, : page_size * 576] = records[:, :, :576].reshape(4, -1)
    storage[:, page_size * 576 : -32] = records[:, :, 576:].reshape(4, -1)
    return storage[:, :-32].view(4, page_size, 1, 584)


@pytest.mark.parametrize("family,tp,ep", LAYOUTS)
@pytest.mark.parametrize("padded", [False, True], ids=["unmodified", "tp-padding"])
def test_native_layout(monkeypatch, family, tp, ep, padded):
    expected = expected_readers(family)
    owners = list(dict.fromkeys(owner for _, owner, _ in expected.values()))
    # GLM's index has 64 pooled entries per page (KPool=4). Its native
    # attention and full allocator address all 256 token rows. End the GLM
    # fixture on an incomplete pool group to include a live tail token.
    prefix, page_size = 256, 256
    last = 258 if family == "glm53" else 259
    full_slots = torch.cat((torch.arange(768, 1024), torch.arange(256, last + 1)))
    if family == "glm53":
        glm_cache = byte_rows(torch.arange(1024), 512, 31).view(torch.float8_e4m3fn)[
            :, None, :
        ]
    allocator = SimpleNamespace(page_size=page_size)
    pool = SimpleNamespace(
        req_to_token=torch.stack((torch.zeros_like(full_slots), full_slots))
    )
    freqs = torch.polar(
        torch.ones(len(full_slots), 32),
        torch.arange(len(full_slots))[:, None] * torch.linspace(0.01, 0.4, 32),
    )
    caches = {
        r: native_cache(page_size // r, 7)
        for r in {v[0] for v in expected.values()}
        if family != "glm53"
    }
    window = native_cache(256, 113) if family != "glm53" else None
    head_coverage = []
    for rank in range(tp):
        ob = make_observer(monkeypatch, family, tp, ep, rank)
        assert ob.layers == tuple(expected)
        cold = batch("capture1-cold", torch.arange(prefix))
        warm = batch("capture1-warm", torch.arange(prefix, last))
        decode = batch("capture1-warm", torch.tensor([last]), decode=True)
        for scheduled in (cold, warm, decode):
            ob.observe_native_batch(scheduled, pool, allocator)
            # Eager runner replaces the batch. Pad after the scheduler snapshot;
            # the dummy row has no rid and position zero is also a real prompt token.
            current = copy(scheduled)
            if padded:
                current.real_tokens = len(current.positions)
                pad = (-current.real_tokens) % tp
                current.positions = torch.cat((current.positions, torch.zeros(pad, dtype=torch.long)))
                if scheduled is decode:
                    current.req_pool_indices = torch.cat((current.req_pool_indices, torch.zeros(pad, dtype=torch.long)))
            if scheduled is decode:
                decode = current
            for owner in owners:
                write(ob, current, owner, expected[owner][0], full_slots, freqs)
            if scheduled is cold:
                ob.release(cold.rids[0], finish="stop")
                receipt = json.loads(
                    (ob.root / cold.rids[0] / f"rank-{rank}.json").read_text()
                )
                assert (
                    receipt["status"],
                    receipt["prefilled_tokens"],
                    receipt["decode_tokens"],
                ) == ("no_decode_position", prefix, 0)
        state = ob.requests["capture1-warm"]
        assert (state.cached_tokens, state.prefilled_tokens, state.decode_tokens) == (
            prefix,
            last - prefix,
            1,
        )
        h = 64 // tp
        ids = torch.arange(rank * h, (rank + 1) * h)
        for layer, (ratio, owner, index_source) in expected.items():
            page_rows = page_size // ratio
            current_slot, prior_slot = {1: (259, 1023), 2: (129, 511), 4: (64, 255)}[
                ratio
            ]
            if family == "glm53":
                current_slot = last
            selected = torch.tensor([current_slot, prior_slot, current_slot])
            # A hole, a duplicate and a non-admitted entry beyond the kernel length.
            table = torch.tensor([[current_slot, -1, prior_slot, current_slot, 99999]])
            starts = (
                torch.tensor(
                    [
                        (last + 1) // ratio - 1,
                        prefix // ratio - 1,
                        (last + 1) // ratio - 1,
                    ]
                )
                * ratio
            )
            q = torch.zeros(
                1, 64 if window is not None else h, 512, dtype=torch.bfloat16
            )
            q[0, :h] = ids[:, None]
            out = q + 2
            if window is not None:
                sink = torch.arange(64, dtype=torch.float32) + rank
                lse = (sink + 17).view(1, 64, 1)
                swa_table = torch.tensor([[514, -1, 263, 514, 99999]])
                ob.observe(
                    family,
                    layer,
                    decode,
                    q[:, None],
                    out,
                    table,
                    0.125,
                    cache=(caches[ratio], page_rows),
                    heads=slice(0, h),
                    lengths=[4],
                    sink=sink,
                    lse=lse,
                    window=(window, 256, swa_table, [4]),
                )
                out.add_(9)
                ob.observe_post_rope(layer, decode, out[:, :h], freqs)
            else:
                table[:, -1] = -1  # TileLang uses sentinel padding throughout.
                ob.observe(
                    family,
                    layer,
                    decode,
                    q.to(torch.float8_e4m3fn),
                    out,
                    table,
                    0.125,
                    cache=glm_cache,
                    heads=slice(None),
                )
            r = state.candidates[0][layer]
            assert (
                r["compress_ratio"],
                r["kv_owner_layer"],
                r["index_source_layer"],
            ) == (ratio, owner, index_source)
            torch.testing.assert_close(r["head_ids"], ids)
            expected_q = (
                ids[:, None]
                .expand(-1, 512)
                .to(torch.bfloat16 if window is not None else torch.float8_e4m3fn)
            )
            assert r["q"].dtype == expected_q.dtype
            torch.testing.assert_close(
                r["q"].view(torch.uint8), expected_q.contiguous().view(torch.uint8)
            )
            torch.testing.assert_close(
                r["output"].float(), (ids + 2)[:, None].expand(-1, 512).float()
            )
            torch.testing.assert_close(r["selection"], table[0])
            assert r["valid"].tolist() == [True, False, True, True, False]
            torch.testing.assert_close(r["logical"], starts // ratio)
            if window is not None:
                torch.testing.assert_close(r["output_post_rope"], out[0, :h])
                torch.testing.assert_close(r["query_frequency"], freqs[last])
                torch.testing.assert_close(r["sink"], sink[:h])
                torch.testing.assert_close(r["lse"], lse[0, :h, 0])
                torch.testing.assert_close(r["swa_selection"], swa_table[0])
            payload_rank = owners.index(owner) % tp
            assert r["payload_rank"] == payload_rank
            assert ("raw" in r) == (payload_rank == rank)
            if rank == payload_rank:
                dtype = torch.float32 if ratio > 1 else torch.bfloat16
                torch.testing.assert_close(r["raw"], producer(starts, owner, dtype))
                if window is not None:
                    torch.testing.assert_close(r["native"], byte_rows(selected, 584, 7))
                    torch.testing.assert_close(
                        r["swa"], byte_rows(torch.tensor([514, 263, 514]), 584, 113)
                    )
                    torch.testing.assert_close(r["frequencies"], freqs[starts])
                else:
                    torch.testing.assert_close(
                        r["native"], byte_rows(selected, 512, 31)
                    )
                if family == "dsv41":
                    torch.testing.assert_close(
                        r["latent"], producer(starts, owner, dtype).bfloat16() + 1
                    )
        ob.check_native_forward()
        ob.release("capture1-warm", finish="stop")
        ob.finish_writes()
        shard = torch.load(
            ob.root / "capture1-warm" / f"rank-{rank}.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert (shard["family"], shard["rank"], shard["tp_size"], shard["ep_size"]) == (
            family,
            rank,
            tp,
            ep,
        )
        assert shard["prefix_counts"] == dict(
            cached_tokens=prefix, prefilled_tokens=last - prefix, decode_tokens=1
        )
        assert shard["slots"][0].keys() == expected.keys()
        head_coverage.extend(shard["slots"][0][layer]["head_ids"].tolist())
        assert set(ob.native_pages.layers) == {
            o for i, o in enumerate(owners) if i % tp == rank
        }
    assert head_coverage == list(range(64))


@pytest.mark.parametrize("family,tp,ep", LAYOUTS)
def test_wrong_parallel_layout(family, tp, ep):
    for field, value in (
        ("pp_size", 2),
        ("attn_dcp_size", 2),
        ("tp_rank", 1),
        ("tp_size", 2 * tp),
        ("attn_tp_rank", -1),
        ("moe_ep_size", tp if family == "dsv4" else 1),
    ):
        layout = parallel(tp, ep, 0)
        setattr(layout, field, value)
        with pytest.raises(ValueError, match="capture topology"):
            capture.attention_topology(family, layout)


def test_glm_index_reuse_and_missing_sources():
    cfg = config("glm53")
    cfg.indexer_types[7] = "shared"

    def skips(cfg, i):
        return cfg.indexer_types[i] == "shared"

    assert capture.reader_layout("glm53", cfg, skips_index=skips)[7] == capture.Reader(
        1, 7, 3
    )
    cfg.indexer_types[3] = "shared"
    with pytest.raises(ValueError, match="no preceding index source"):
        capture.reader_layout("glm53", cfg, skips_index=skips)
    for field in ("kv_source_layer_ids", "index_source_layer_ids"):
        cfg = config("dsv41")
        getattr(cfg, field).remove(20)  # A C2 source cannot supply a C1 reader.
        with pytest.raises(ValueError, match="no preceding"):
            capture.reader_layout("dsv41", cfg)


def test_page_release_is_in_full_allocator_units(monkeypatch):
    ob = make_observer(monkeypatch, "dsv41", 4, 4, 0)
    ob.native_allocator = object()
    monkeypatch.setattr(capture, "_CAPTURE", ob)
    pages = ob.native_pages
    src = torch.tensor([0, 1])
    raw = torch.arange(1024).reshape(2, 512).float()
    for layer, rows in ((2, 128), (20, 256)):
        pages.store(
            layer,
            raw,
            src,
            [3 * rows, rows],
            page_rows=rows,
            latent=raw.bfloat16(),
            group_position=src,
        )
    size = pages.nbytes
    capture.native_free_pages(object(), [torch.tensor([3])])
    assert pages.page_count == 4 and pages.nbytes == size
    capture.native_free_pages(ob.native_allocator, [torch.tensor([3])])
    assert pages.page_count == 2 and pages.nbytes == size // 2
    for layer, rows in ((2, 128), (20, 256)):
        with pytest.raises(RuntimeError, match="lacks raw"):
            pages.gather(layer, [3 * rows])
        torch.testing.assert_close(pages.gather(layer, [rows]), raw[1:])
        pages.store(
            layer,
            raw + 4,
            src[:1],
            [3 * rows + 1],
            page_rows=rows,
            latent=raw.bfloat16(),
            group_position=src,
        )
        with pytest.raises(RuntimeError, match="lacks raw"):
            pages.gather(layer, [3 * rows])
        torch.testing.assert_close(pages.gather(layer, [3 * rows + 1]), raw[:1] + 4)
    capture.native_clear_pages(ob.native_allocator)
    assert ob.native_pages.page_count == ob.raw_bytes() == 0


def test_rejected_writes_leave_shadow_intact(monkeypatch):
    pages = capture.NativePages()
    src, raw = torch.arange(2), torch.ones(2, 512)
    pages.store(2, raw, src[:1], [64])
    size = pages.nbytes
    for slots in ([128, 64], [128, 128]):
        with pytest.raises(RuntimeError, match="reused"):
            pages.store(2, raw + 1, src, slots)
    with pytest.raises(ValueError, match="counts disagree"):
        pages.store(2, raw, src[:1], [128, 129])
    monkeypatch.setattr(capture, "NATIVE_SHADOW_LIMIT", size)
    with pytest.raises(RuntimeError, match="budget"):
        pages.store(2, raw, src, [65, 128])
    assert (pages.page_count, pages.nbytes) == (1, size)
    for slot in (65, 128):
        with pytest.raises(RuntimeError, match="lacks raw"):
            pages.gather(2, [slot])
    torch.testing.assert_close(pages.gather(2, [64]), raw[:1])


def test_partial_group_rebind_and_empty_selection(monkeypatch):
    ob = make_observer(monkeypatch, "dsv41", 4, 4, 0)
    pool = torch.tensor([[768, 769, 770, 771, 772]])
    ob.native_token_pool = SimpleNamespace(req_to_token=pool)

    def new_batch():
        return SimpleNamespace(req_pool_indices=torch.tensor([0]))

    first = new_batch()
    assert ob.native_logical_positions(first, 0, 4, [772, 768], 1) == [4, 0]
    assert ob.native_logical_positions(first, 0, 4, [385, 384, 385], 2) == [1, 0, 1]
    with pytest.raises(RuntimeError, match="outside"):
        ob.native_logical_positions(first, 0, 4, [386], 2)
    pool[0] -= 512
    second = new_batch()
    assert ob.native_logical_positions(second, 0, 4, [128], 2) == [0]
    with pytest.raises(RuntimeError, match="outside"):
        ob.native_logical_positions(second, 0, 4, [384], 2)
    valid, slots = ob.selection(torch.tensor([-1, 500]), 1)
    assert not valid.any() and slots.numel() == 0
    assert capture.native_v4_records(native_cache(128, 3), slots, 128).shape == (0, 584)
    with pytest.raises(ValueError, match="selection length"):
        ob.selection(torch.tensor([-1]), 2)


def test_missing_hook_fails_before_receipt(monkeypatch):
    ob = make_observer(monkeypatch, "glm53", 8, 8, 6)
    rid = "capture1-missing"
    req = ob.request(rid)
    req.decode_tokens = 1
    with pytest.raises(RuntimeError, match="missed all 1 decode"):
        ob.release(rid, finish="stop")
    assert not (ob.root / rid).exists()


def test_forward_scope_clears_on_error(monkeypatch):
    runner = SimpleNamespace(
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        model_config=SimpleNamespace(hf_text_config=None),
    )
    observer = SimpleNamespace()
    monkeypatch.setattr(capture, "begin_forward", lambda *args: observer)
    monkeypatch.setattr(capture, "_MEASURE", False)
    with pytest.raises(ValueError, match="failure"):
        with capture.capture_forward(object(), runner):
            assert capture.active() is observer
            raise ValueError("forward failure")
    assert capture.active() is None


def test_mixed_decode_reads_query_and_request_from_distinct_rows(monkeypatch):
    ob = make_observer(monkeypatch, "glm53", 4, 4, 0)
    allocator = SimpleNamespace(page_size=256)
    # The running request is scheduler row 2 (pool row 1), with Q at token 3.
    pool = SimpleNamespace(req_to_token=torch.tensor([[0, 0], [256, 257], [768, 769]]))
    rid = "capture1-running"
    ob.max_active = 3
    ob.observe_native_batch(batch(rid, torch.tensor([0])), pool, allocator)
    scheduled = batch("capture1-chunk", torch.tensor([0, 1, 0, 1]))
    scheduled.rids += ["capture1-one-token-prompt", rid]
    scheduled.forward_mode.is_mixed = lambda: True
    scheduled.extend_seq_lens_cpu = [2, 1, 1]
    scheduled.extend_prefix_lens_cpu = [0, 0, 1]
    scheduled.req_pool_indices = torch.tensor([0, 2, 1])
    ob.observe_native_batch(scheduled, pool, allocator, [SimpleNamespace(rid=rid)])
    # Runner reclassifies MIXED to EXTEND and appends TP dummy rows.
    eager = copy(scheduled)
    eager.forward_mode = batch("", torch.tensor([0])).forward_mode
    eager.positions = torch.tensor([0, 1, 0, 1, 0, 0, 0, 0])
    assert list(ob.choose(eager)) == [3]
    assert [(ob.requests[r].prefilled_tokens, ob.requests[r].decode_tokens)
            for r in scheduled.rids] == [(2, 0), (1, 0), (1, 1)]
    assert not ob.requests[scheduled.rids[1]].candidates
    layer = ob.layers[0]
    locations = torch.tensor([512, 513, 768, 257, 0, 0, 0, 0])
    raw = producer(torch.arange(8), layer, torch.bfloat16)
    q = torch.arange(8).view(-1, 1, 1).expand(8, 16, 512).to(torch.float8_e4m3fn)
    output = q.bfloat16() + 10
    table = torch.full((8, 1), 9999)
    table[3, 0] = 257
    cache = byte_rows(torch.arange(1024), 512, 31).view(torch.float8_e4m3fn)
    for layer in ob.layers:
        ob.store("glm53", layer, eager, raw, locations, torch.ones(512).bfloat16(), 1e-6)
        ob.observe("glm53", layer, eager, q, output, table, 1.0, cache=cache, heads=slice(None))
    ob.check_native_forward()
    record = ob.requests[rid].candidates[0][ob.layers[0]]
    assert record["logical"].tolist() == [1] and record["position"] == 1
    torch.testing.assert_close(record["q"].float(), torch.full((16, 512), 3.0))
    torch.testing.assert_close(record["output"], output[3])
    torch.testing.assert_close(record["raw"], raw[3:4])


def test_mixed_without_scheduler_provenance_fails(monkeypatch):
    ob = make_observer(monkeypatch, "glm53", 4, 4, 0)
    mixed = batch("capture1-unknown", torch.tensor([7]))
    mixed.forward_mode.is_mixed = lambda: True
    with pytest.raises(RuntimeError, match="missing scheduled decode identities"):
        ob.observe_native_batch(mixed, None, SimpleNamespace(page_size=256))


def test_missed_reservoir_replacement_fails_at_forward_exit(monkeypatch):
    ob = make_observer(monkeypatch, "glm53", 4, 4, 0)
    rid = "capture1-replace"
    old = ob.request(rid)
    # Pos 2 has a better priority, so missing it must fail even though pos 1
    # was fully observed and the request already reached quota.
    monkeypatch.setattr(capture, "sample_priority", lambda rid, pos: -pos)
    ob.sample(rid, 1)
    old.candidates[0] = {layer: {"position": 1} for layer in ob.layers}
    allocator = SimpleNamespace(page_size=256)
    planned = batch(rid, torch.tensor([2]), decode=True)
    runner = SimpleNamespace(req_to_token_pool=None, token_to_kv_pool_allocator=allocator,
                             model_config=SimpleNamespace(hf_text_config=None))
    def begin(batch, pool, allocator, config, decoding_reqs):
        ob.observe_native_batch(batch, pool, allocator, decoding_reqs)
        return ob
    monkeypatch.setattr(capture, "begin_forward", begin)
    monkeypatch.setattr(capture, "_MEASURE", False)
    with pytest.raises(RuntimeError, match="Incomplete native decode observation.*position 2"):
        with capture.capture_forward(planned, runner):
            pass  # A dispatch that bypasses every attention hook.
    assert capture.active() is None and ob.native_forward is None


@pytest.mark.parametrize("family", ["dsv4", "dsv41", "glm53"])
def test_native_startup_schedule(family):
    # Even with TileLang requested, DeepSeek mixed execution can bypass the
    # paged kernel. GLM needs raw FP8 and the same paged TileLang boundary.
    settings = dict(prefill_backend="tilelang", decode_backend="tilelang", kv_dtype="fp8_e4m3")
    capture.validate_native_schedule(family, mixed=False, attn_dp=False, **settings)
    if family == "glm53":
        capture.validate_native_schedule(family, mixed=True, attn_dp=False, **settings)
        for change in (dict(prefill_backend=None), dict(decode_backend=None), dict(kv_dtype="bfloat16")):
            with pytest.raises(ValueError, match="enable-mixed-chunk"):
                capture.validate_native_schedule(family, mixed=True, attn_dp=False, **(settings | change))
    else:
        with pytest.raises(ValueError, match="enable-mixed-chunk"):
            capture.validate_native_schedule(family, mixed=True, attn_dp=False, **settings)
    with pytest.raises(ValueError, match="data parallelism"):
        capture.validate_native_schedule(family, mixed=False, attn_dp=True, **settings)


@pytest.mark.parametrize("family", ["dsv4", "glm53", "dsv41"])
def test_padding_cannot_hide_a_live_destination(monkeypatch, family):
    ob = make_observer(monkeypatch, family, 4, 1 if family == "dsv4" else 4, 0)
    layer = ob.layers[0]
    scheduled = batch("capture1-bad-pad", torch.tensor([3]))
    ob.observe_native_batch(scheduled, None, SimpleNamespace(page_size=256))
    eager = copy(scheduled)
    eager.positions = torch.tensor([3, 0])
    ratio = ob.readers[layer].ratio
    locations = torch.tensor([259 // ratio, 512 // ratio])
    with pytest.raises(RuntimeError, match="padding must have dummy write locations"):
        if family == "dsv41":
            raw = torch.ones(2, 512, dtype=torch.bfloat16)
            obj = SimpleNamespace(layer_id=layer, compress_ratio=ratio, freqs_cis=None,
                                  compressor=SimpleNamespace(norm=SimpleNamespace(weight=raw[0], eps=1e-6)))
            ob.store_v41(obj, raw if ratio == 1 else raw.float(), raw, locations,
                         eager.positions, 256 // ratio)
        else:
            ob.map_writes(eager, family, locations)
    assert ob.native_pages.page_count == 0
