"""Opt-in observations of Native sparse attention for offline selector training.

Author: Winston Cai.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch

_ROOT = os.getenv("REMNANT_NATIVE_CAPTURE_DIR")
_CAPTURE = None
_PREFIX_MODE = os.getenv("REMNANT_NATIVE_CAPTURE_PREFIX")
_PREFIX = _PREFIX_MODE == "trajectory"
_NATIVE = _PREFIX_MODE == "native" and bool(_ROOT)
NATIVE_PAGE_ROWS = 64
NATIVE_SHADOW_LIMIT = 16 * 2**30  # Host memory per TP rank.
_TRAJECTORY_RID = re.compile(r"capture[14]-[^-]+-[0-9a-f]{32}-([0-9a-f]{32})-(more|last)(-fixed)?")
_MEASURE = os.getenv("REMNANT_NATIVE_CAPTURE_MEASURE") == "1"
# The raw stores and selections below are qualified for these producer paths.
LAYERS = {"dsv4": tuple(range(2, 43, 2)), "glm53": tuple(range(3, 44, 4))}


def enabled() -> bool:
    return bool(_ROOT)


def capture_request(rid: str) -> bool:
    return enabled() and rid.startswith(("capture1-", "capture4-"))


def sample_priority(rid: str, ordinal: int) -> int:
    key = rid.split("-", 2)[1]  # Quota and client attempt do not affect priorities.
    return int.from_bytes(
        hashlib.blake2b(f"42:{key}:{ordinal}".encode(), digest_size=8).digest(), "big"
    )


def native_v4_records(cache, indices, page_size):
    cache = cache.view(torch.uint8).reshape(cache.shape[0], -1)
    page, offset = indices // page_size, indices % page_size
    values = cache[
        page[:, None],
        offset[:, None] * 576 + torch.arange(576, device=cache.device),
    ]
    scales = cache[
        page[:, None],
        page_size * 576 + offset[:, None] * 8 + torch.arange(8, device=cache.device),
    ]
    return torch.cat((values, scales), dim=-1)


def host_indices(values, device):
    return torch.tensor(values, dtype=torch.long, device=device)


@dataclass
class Request:
    # Independent requests hold their active physical-to-logical mappings.
    slots: dict[int, int] = field(default_factory=dict)
    raw: dict[int, torch.Tensor] = field(default_factory=dict)
    # Captured pages are owned in logical order. Slot addresses are only used
    # for this request's current attention selections.
    pages: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    raw_end: int = 0
    cached_tokens: int = 0
    prefilled_tokens: int = 0
    decode_tokens: int = 0
    decode_started: bool = False
    namespace: str | None = None
    candidates: dict[int, dict[int, dict]] = field(default_factory=dict)
    priorities: dict[int, int] = field(default_factory=dict)


@dataclass
class RetainedPrefix:
    pages: dict[int, dict[int, torch.Tensor]]
    # Canonical full-pool page IDs, in logical order. Scoped to a radix
    # namespace that is unique per trajectory attempt.
    native_pages: list[int]

    def truncate(self, count, page_rows):
        del self.native_pages[count:]
        self.pages = trim_pages(self.pages, count * page_rows)


# Multi-page tensor blocks keep allocation and gather overhead bounded. Native
# page boundaries still determine how many logical rows are valid.
RAW_BLOCK_ROWS = 2048


def trim_pages(layers, valid_rows):
    blocks = (valid_rows + RAW_BLOCK_ROWS - 1) // RAW_BLOCK_ROWS
    return {layer: {i: t for i, t in pages.items() if i < blocks} for layer, pages in layers.items()}


class NativePages:
    """Host shadow of raw C4 rows in the stock, non-compacting page allocator."""

    def __init__(self):
        self.layers: dict[int, dict[int, tuple[torch.Tensor, int]]] = {}
        self.page_count = 0

    def store(self, layer, raw, sources, slots):
        groups = {}
        for index, slot in enumerate(slots):
            page, offset = divmod(slot, NATIVE_PAGE_ROWS)
            if page <= 0:
                raise RuntimeError("zero or negative C4 slot in Native capture")
            groups.setdefault(page, []).append((index, offset))
        pages = self.layers.setdefault(layer, {})
        fresh = sum(page not in pages for page in groups)
        if (self.page_count + fresh) * NATIVE_PAGE_ROWS * 512 * 4 > NATIVE_SHADOW_LIMIT:
            raise RuntimeError("Native C4 host shadow exceeded its budget")
        values = raw.index_select(0, sources).detach().cpu()
        for page, jobs in groups.items():
            src, offsets = zip(*jobs)
            if page not in pages:
                pages[page] = (torch.empty((NATIVE_PAGE_ROWS, 512), dtype=torch.float32), 0)
                self.page_count += 1
            tensor, present = pages[page]
            if len(set(offsets)) != len(offsets) or any(present & (1 << i) for i in offsets):
                raise RuntimeError(f"Native C4 slot was reused without a page release: {page}/{layer}")
            tensor[list(offsets)] = values[list(src)]
            pages[page] = tensor, present | sum(1 << i for i in offsets)

    def gather(self, layer, slots):
        rows = []
        pages = self.layers.get(layer, {})
        for slot in slots:
            page, offset = divmod(slot, NATIVE_PAGE_ROWS)
            tensor, present = pages.get(page, (None, 0))
            if tensor is None or not present & (1 << offset):
                raise RuntimeError(f"Native cache hit lacks raw C4 page {page}/{layer}/{offset}")
            rows.append(tensor[offset])
        return torch.stack(rows) if rows else torch.empty((0, 512), dtype=torch.float32)

    def evict(self, pages):
        for layer in self.layers.values():
            for page in pages:
                if layer.pop(page, None) is not None:
                    self.page_count -= 1

    def keep_layers(self, layers):
        for layer in set(self.layers) - set(layers):
            self.page_count -= len(self.layers.pop(layer))


def native_free_pages(allocator, page_batches):
    if _NATIVE and _CAPTURE is not None and allocator is _CAPTURE.native_allocator:
        _CAPTURE.native_pages.evict({page for indices in page_batches for page in indices.tolist()})


def native_clear_pages(allocator):
    if _NATIVE and _CAPTURE is not None and allocator is _CAPTURE.native_allocator:
        _CAPTURE.native_pages = NativePages()


def successful(rid, finish):
    match = trajectory_rid(rid)
    return finish == "stop" or (finish == "length" and match is not None and match[3])


def trajectory_enabled():
    return _PREFIX and enabled()


def trajectory_rid(rid):
    return _TRAJECTORY_RID.fullmatch(rid) if trajectory_enabled() and capture_request(rid) else None


def fixed_selection(batch):
    return trajectory_enabled() and batch.rids and any(
        rid.endswith("-fixed") and trajectory_rid(rid) is not None for rid in batch.rids
    )


def order_fixed_selection(physical, logical):
    """Keep diagnostic attention accumulation order independent of physical slots."""
    order = logical.masked_fill(physical < 0, torch.iinfo(logical.dtype).max).argsort(
        dim=-1, stable=True,
    )
    physical.copy_(physical.gather(-1, order))
    logical.copy_(logical.gather(-1, order))


def prefix_limit(req, page_size):
    match = trajectory_rid(req.rid)
    if match is None:
        if _PREFIX and capture_request(req.rid):
            raise ValueError("missing trajectory namespace for V4 capture")
        return None
    if req.cache_salt != match[1] or page_size % 4:
        raise ValueError("invalid V4 capture namespace or native page size")
    observer = live()
    observer.page_rows = page_size // 4
    state = observer.requests.get(req.rid)
    if state is not None:
        # Chunked prefill can rematch this same request's completed pages.
        return state.raw_end * 4
    prefix = observer.retained.get(match[1])
    return len(prefix.native_pages) * page_size if prefix is not None else 0


def begin_forward(batch, token_pool, allocator=None):
    if _NATIVE and batch.rids:
        if not all(map(capture_request, batch.rids)):
            raise RuntimeError("Native capture requires a dedicated server for observed requests")
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

        full = getattr(allocator, "full_attn_allocator", allocator)
        if type(full) is not PagedTokenToKVPoolAllocator or full.page_size != NATIVE_PAGE_ROWS * 4:
            raise RuntimeError("Native capture requires the non-compacting 256-token page allocator")
        live().observe_native_batch(batch, token_pool, full)
    if _PREFIX and enabled() and batch.rids and any(map(capture_request, batch.rids)):
        live().adopt(batch, token_pool)


def release_prefix(req, tree_cache, checkpointed):
    match = trajectory_rid(req.rid)
    if match is None or _CAPTURE is None:
        return
    observer = _CAPTURE
    if not checkpointed or match[2] == "last":
        observer.retained.pop(match[1], None)
        return
    state = observer.requests.get(req.rid)
    if state is None or req.finished_reason is None or not successful(req.rid, req.finished_reason.to_json()["type"]):
        observer.retained.pop(match[1], None)
        return
    page_size = tree_cache.page_size
    length = min(len(req.origin_input_ids), req.kv.cache_protected_len, state.raw_end * 4)
    native_pages = tree_cache.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, : length // page_size * page_size : page_size
    ].div(page_size, rounding_mode="floor").tolist()
    retained = RetainedPrefix(state.pages, native_pages)
    retained.truncate(len(native_pages), observer.page_rows)
    if native_pages:
        observer.retained[match[1]] = retained


def evict_prefix(full_locations, page_size):
    if not (trajectory_enabled() and _CAPTURE is not None and _CAPTURE.retained):
        return
    pages = set(full_locations[::page_size].div(page_size, rounding_mode="floor").tolist())
    for namespace, prefix in tuple(_CAPTURE.retained.items()):
        first = next((i for i, page in enumerate(prefix.native_pages) if page in pages), None)
        if first is not None:
            prefix.truncate(first, _CAPTURE.page_rows)
            if not prefix.native_pages:
                del _CAPTURE.retained[namespace]


def probe_eviction(observer, tree_cache):
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams

    before = observer.raw_bytes()
    if observer.requests or len(observer.retained) != 1 or before <= 0:
        raise RuntimeError("one retained and idle trajectory is required for the eviction probe")
    evicted = tree_cache.evict(EvictParams(num_tokens=tree_cache.full_evictable_size()))
    after = observer.raw_bytes()
    if evicted.num_tokens_evicted <= 0 or observer.retained or after:
        raise RuntimeError("Native radix eviction left retained C4 capture pages")
    path = observer.root / f"eviction-{observer.rank}.json"
    path.write_text(json.dumps(dict(rank=observer.rank, native_evicted_tokens=evicted.num_tokens_evicted,
                                    raw_bytes_before=before, raw_bytes_after=after)))


def live():
    global _CAPTURE
    if _CAPTURE is None:
        _CAPTURE = Observer()
    return _CAPTURE


class Measurement:
    """Sample device memory at forward boundaries and time model work on its CUDA stream."""

    def __init__(self):
        self.pending = deque()
        self.minimum_free = torch.cuda.mem_get_info()[0]
        self.peak_active = self.peak_raw_bytes = self.retractions = 0
        self.tokens = {"prefill": 0, "decode": 0}
        self.seconds = {"prefill": 0.0, "decode": 0.0}
        torch.cuda.reset_peak_memory_stats()

    def drain(self):
        while self.pending and self.pending[0][2].query():
            phase, start, end = self.pending.popleft()
            self.seconds[phase] += start.elapsed_time(end) / 1000

    def begin(self, batch):
        self.drain()
        self.minimum_free = min(self.minimum_free, torch.cuda.mem_get_info()[0])
        phase = "decode" if batch.forward_mode.is_decode() else "prefill"
        self.tokens[phase] += len(batch.rids) if phase == "decode" else sum(batch.extend_seq_lens_cpu)
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        return phase, start

    def finish(self, timing, observer):
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.pending.append((*timing, end))
        self.minimum_free = min(self.minimum_free, torch.cuda.mem_get_info()[0])
        self.peak_active = max(self.peak_active, len(observer.requests))
        self.peak_raw_bytes = max(self.peak_raw_bytes, observer.raw_bytes())

    def write(self, root, rank):
        torch.cuda.synchronize()
        self.drain()
        path = root / f"measurement-{rank}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(
            rank=rank, peak_active_requests=self.peak_active, peak_raw_bytes=self.peak_raw_bytes,
            minimum_sampled_free_bytes=self.minimum_free, retractions=self.retractions,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            forward_tokens=self.tokens, forward_seconds=self.seconds,
            forward_tokens_per_second={
                phase: self.tokens[phase] / seconds if seconds else None
                for phase, seconds in self.seconds.items()
            },
        )))
        temporary.replace(path)


def begin_measurement(batch):
    if not (_MEASURE and enabled() and batch.rids and any(map(capture_request, batch.rids))):
        return None
    observer = live()
    if observer.measurement is None:
        observer.measurement = Measurement()
    return observer.measurement.begin(batch)


def finish_measurement(timing):
    if timing is not None:
        observer = live()
        observer.measurement.finish(timing, observer)


def flush(tree_cache):
    if _CAPTURE is not None:
        if (trajectory_enabled() and _CAPTURE.audit
                and (_CAPTURE.root / "probe-eviction").is_file()):
            probe_eviction(_CAPTURE, tree_cache)
        if _CAPTURE.measurement is not None:
            _CAPTURE.measurement.write(_CAPTURE.root, _CAPTURE.rank)
            _CAPTURE.measurement = None
        _CAPTURE.retained.clear()
        _CAPTURE.invalid.clear()


class Observer:
    def __init__(self):
        from sglang.srt.runtime_context import get_parallel

        self.root = Path(_ROOT)
        self.family = os.environ["REMNANT_NATIVE_CAPTURE_MODEL"]
        self.layers = LAYERS[self.family]
        self.rank = get_parallel().tp_rank
        self.audit = os.getenv("REMNANT_NATIVE_CAPTURE_AUDIT") == "1"
        self.max_active = int(os.environ["REMNANT_NATIVE_CAPTURE_CONCURRENCY"])
        self.max_rows = int(os.environ["REMNANT_NATIVE_CAPTURE_CONTEXT"])
        if self.family == "dsv4":
            self.max_rows = (self.max_rows + 3) // 4
        if not 0 <= self.rank < 4 or self.max_active < 1 or self.max_rows < 1:
            raise ValueError("Native capture requires TP4 and bounded positive sizes")
        self.native_allocator = None
        self.native_token_pool = None
        self.native_pages = NativePages() if _NATIVE else None
        self.requests = {}
        self.owners = {}
        self.invalid = set()
        self.measurement = None
        self.retained: dict[str, RetainedPrefix] = {}
        self.page_rows = 0
        self.jobs = queue.Queue(maxsize=2)
        self.error = None
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.writer.start()

    def accepts(self, rid):
        return capture_request(rid) and rid not in self.invalid

    def request(self, rid):
        if self.error is not None:
            raise RuntimeError("Native capture writer failed") from self.error
        if rid not in self.requests:
            if len(self.requests) + (len(self.retained) if _PREFIX else 0) >= self.max_active:
                raise RuntimeError("Native capture admission exceeded the raw GPU buffer budget")
            self.requests[rid] = Request()
        return self.requests[rid]

    def owns(self, layer):
        if layer not in self.layers:
            raise ValueError(f"unexpected {self.family} capture layer {layer}")
        return self.audit or (self.layers.index(layer) % 4 == self.rank)

    def observe_native_batch(self, batch, token_pool, full):
        if self.native_allocator is not None and self.native_allocator is not full:
            raise RuntimeError("Native full-page allocator changed during capture")
        self.native_allocator = full
        if self.audit and (self.root / "audit-complete").is_file():
            if self.requests:
                raise RuntimeError("all-rank audit must drain before switching to owner-only capture")
            self.audit = False
            self.native_pages.keep_layers(layer for layer in self.layers if self.owns(layer))
        self.native_token_pool = token_pool
        for i, rid in enumerate(batch.rids):
            if not self.accepts(rid):
                raise RuntimeError(f"Native capture request was retracted: {rid}")
            new = rid not in self.requests
            state = self.request(rid)
            if batch.forward_mode.is_extend():
                if new:
                    state.cached_tokens = batch.extend_prefix_lens_cpu[i]
                state.prefilled_tokens += batch.extend_seq_lens_cpu[i]
            elif batch.forward_mode.is_decode() and not new:
                state.decode_tokens += 1
            else:
                raise RuntimeError("Native capture requires ordinary extend/decode")

    def native_logical_positions(self, batch, row, position, physical):
        # Read the current request row so a canonical radix rebind also rebinds
        # the shadow lookup. A physical slot may have multiple request readers.
        # The eager decode runner copies ForwardBatch. Cache lookups on the
        # actual batch that reaches attention and keep pool ownership here.
        maps = getattr(batch, "_remnant_capture_logical_maps", None)
        if maps is None:
            maps = batch._remnant_capture_logical_maps = {}
        if row not in maps:
            pool = self.native_token_pool.req_to_token
            index = batch.req_pool_indices[row]
            full = pool[index, 3:position + 1:4].div(4, rounding_mode="floor").tolist()
            logical = {slot: i for i, slot in enumerate(full)}
            if len(logical) != len(full) or 0 in logical:
                raise RuntimeError("Native request has duplicate or dummy C4 slots")
            maps[row] = logical
        logical = maps[row]
        if any(slot not in logical for slot in physical):
            raise RuntimeError("Native attention selected a row outside the live request")
        return [logical[slot] for slot in physical]

    def raw_bytes(self):
        active = sum(t.numel() * t.element_size() for r in self.requests.values() for t in r.raw.values())
        page_sets = [r.pages for r in self.requests.values()] + [p.pages for p in self.retained.values()]
        return active + sum(
            t.numel() * t.element_size() for layers in page_sets for pages in layers.values() for t in pages.values()
        )

    def adopt(self, batch, token_pool):
        extending = batch.forward_mode.is_extend()
        for index, rid in enumerate(batch.rids):
            if not self.accepts(rid):
                continue
            match = trajectory_rid(rid)
            if match is None:
                raise ValueError("a trajectory capture request must carry its namespace and final-turn marker")
            new = rid not in self.requests
            namespace = match[1]
            if new and any(state.namespace == namespace for state in self.requests.values()):
                raise ValueError("overlapping turns in the same V4 capture namespace")
            inherited = self.retained.pop(namespace, None) if new else None
            request = self.request(rid)
            request.namespace = namespace
            if extending:
                prefix_length = batch.extend_prefix_lens_cpu[index]
                request.prefilled_tokens += batch.extend_seq_lens_cpu[index]
            elif batch.forward_mode.is_decode():
                request.decode_tokens += 1
                if request.decode_started:
                    continue
                request.decode_started = True
                prefix_length = request.raw_end * 4
            else:
                raise RuntimeError("V4 trajectory capture requires ordinary extend/decode")
            pool_index = batch.req_pool_indices[index]
            full_slots = token_pool.req_to_token[pool_index, :prefix_length]
            if new and prefix_length:
                page_size = self.page_rows * 4
                if not page_size or prefix_length % page_size:
                    raise ValueError("V4 reused prefix does not end on a full page")
                native_pages = full_slots[::page_size].div(page_size, rounding_mode="floor").tolist()
                if inherited is None or native_pages != inherited.native_pages[:len(native_pages)]:
                    raise ValueError("Native radix hit lacks the corresponding raw C4 pages")
                inherited.truncate(len(native_pages), self.page_rows)
                request.pages = inherited.pages
                request.raw_end = prefix_length // 4
                request.cached_tokens = prefix_length
            raw_rows = prefix_length // 4
            if raw_rows > request.raw_end:
                raise ValueError("Native radix hit exceeds the captured C4 prefix")
            request.raw_end = raw_rows
            request.pages = trim_pages(request.pages, raw_rows)
            # Rebuild after chunk checkpoints and on entry to decode. The
            # radix tree may have rebound the request to canonical slots.
            physical = full_slots[3::4].div(4, rounding_mode="floor").tolist()
            request.slots = {loc: logical for logical, loc in enumerate(physical)}
            if len(request.slots) != len(physical):
                raise ValueError("duplicate physical slots inside the V4 prefix")

    def store_pages(self, request, layer, raw, sources, destinations):
        pages = request.pages.setdefault(layer, {})
        values = raw.index_select(0, sources)
        consumed = 0
        for page, start, stop in destinations:
            target = pages.get(page)
            if target is None:
                rows = min(RAW_BLOCK_ROWS, self.max_rows - page * RAW_BLOCK_ROWS)
                target = pages[page] = raw.new_empty((rows, 512))
            first = start % RAW_BLOCK_ROWS
            count = stop - start
            target[first:first + count] = values[consumed:consumed + count]
            consumed += count

    def gather_pages(self, state, layer, logical_positions, prototype):
        # Batch gathers by block, then restore the exact selection order.
        # The inverse permutation includes duplicate selections.
        grouped = {}
        for order, logical in enumerate(logical_positions):
            if not 0 <= logical < state.raw_end:
                raise ValueError("selected C4 position outside the captured raw prefix")
            block, offset = divmod(logical, RAW_BLOCK_ROWS)
            grouped.setdefault(block, []).append((order, offset))
        if not grouped:
            return prototype.new_empty((0, 512), dtype=torch.float32)
        inverse = [0] * len(logical_positions)
        fragments = []
        cursor = 0
        for block, group in grouped.items():
            offsets = [offset for _, offset in group]
            fragments.append(state.pages[layer][block].index_select(0, host_indices(offsets, prototype.device)))
            for order, _ in group:
                inverse[order] = cursor
                cursor += 1
        return torch.cat(fragments).index_select(0, host_indices(inverse, prototype.device))

    def map_writes(self, batch, family, locations, plan=None):
        # Every sparse layer writes the same physical token/C4 address on the
        # qualified backend. CPU mapping is computed once for this forward.
        existing = getattr(batch, "_remnant_capture_writes", None)
        if existing is not None:
            return existing
        rids = batch.rids
        positions = batch.positions.detach().cpu().tolist()
        if batch.forward_mode.is_decode():
            owners = rids
        elif batch.forward_mode.is_extend():
            owners = [
                rid
                for rid, count in zip(rids, batch.extend_seq_lens_cpu, strict=True)
                for _ in range(count)
            ]
        else:
            raise RuntimeError("Native capture requires ordinary extend/decode")
        if len(positions) != len(owners):
            raise RuntimeError("capture cannot map a padded or sharded token batch")
        physical = locations.detach().cpu().tolist()
        if len(physical) != len(owners):
            raise RuntimeError("Native capture write locations do not match the token batch")
        if family == "dsv4":
            words = plan[1].detach().cpu().contiguous().view(torch.int32).reshape(-1, 4)
            writes = (
                (row, row if plan.is_decode else word1 & 0xFFFF, (length - 4) // 4)
                for row, (length, word1, *_) in enumerate(words.tolist())
                if length >= 4 and length % 4 == 0
            )
        else:
            writes = ((row, row, pos) for row, pos in enumerate(positions))
        if _NATIVE:
            selected = []
            for row, token, logical in writes:
                if self.accepts(owners[token]) and physical[token] > 0:
                    if physical[token] % NATIVE_PAGE_ROWS != logical % NATIVE_PAGE_ROWS:
                        raise RuntimeError("Native C4 write offset does not match the logical row")
                    selected.append((row, physical[token]))
            result = None
            if selected:
                rows, slots = zip(*selected)
                result = host_indices(rows, locations.device), slots
            batch._remnant_capture_writes = (result,)
            return (result,)
        groups = {}
        for row, token, logical in writes:
            rid = owners[token]
            if not self.accepts(rid) or physical[token] < 0:
                continue
            if not 0 <= logical < self.max_rows:
                raise RuntimeError(f"Native capture exceeded configured context for {rid}")
            request = self.request(rid)
            loc = physical[token]
            owner = self.owners.get(loc)
            if not _PREFIX and owner is not None and owner != rid:
                raise RuntimeError(f"Native capture detected live slot sharing: {loc}")
            previous = request.slots.setdefault(loc, logical)
            if previous != logical:
                raise RuntimeError(f"Native capture slot changed position during {rid}")
            if not _PREFIX:
                self.owners[loc] = rid
            sources, destinations = groups.setdefault(rid, ([], []))
            sources.append(row)
            destinations.append(logical)
        result = {}
        for rid, (src, dst) in groups.items():
            sources = host_indices(src, locations.device)
            if _PREFIX:
                state = self.requests[rid]
                if dst != list(range(state.raw_end, state.raw_end + len(dst))):
                    ordered = sorted(zip(dst, src))
                    if [logical for logical, _ in ordered] != list(range(state.raw_end, state.raw_end + len(dst))):
                        raise RuntimeError(f"non-contiguous V4 raw rows for {rid}")
                    dst, src = zip(*ordered)
                    sources = host_indices(src, locations.device)
                state.raw_end += len(dst)
                spans = []
                start, stop = dst[0], dst[-1] + 1
                while start < stop:
                    page = start // RAW_BLOCK_ROWS
                    end = min((page + 1) * RAW_BLOCK_ROWS, stop)
                    spans.append((page, start, end))
                    start = end
                result[rid] = sources, spans
            else:
                result[rid] = sources, host_indices(dst, locations.device)
        batch._remnant_capture_writes = result
        return result

    def store(self, family, layer, batch, raw, locations, weight, eps, plan=None, freqs=None):
        if self.family != family or not self.owns(layer):
            return
        if not batch.rids or not any(map(self.accepts, batch.rids)):
            return
        dtype = torch.float32 if family == "dsv4" else torch.bfloat16
        if raw.dtype != dtype or raw.shape[-1] != 512 or weight.dtype != dtype:
            raise ValueError("unexpected Native raw latent or RMSNorm dtype/dimension")
        constants = getattr(batch, "_remnant_capture_constants", None)
        if constants is None:
            constants = batch._remnant_capture_constants = {}
        constants[layer] = (weight, float(eps), freqs)
        writes = self.map_writes(batch, family, locations, plan)
        if _NATIVE:
            selected, = writes
            if selected is not None:
                sources, slots = selected
                self.native_pages.store(layer, raw.reshape(-1, 512), sources, slots)
            return
        for rid, (sources, destinations) in writes.items():
            state = self.requests[rid]
            if _PREFIX:
                self.store_pages(state, layer, raw.reshape(-1, 512), sources, destinations)
                continue
            slab = state.raw.get(layer)
            if slab is None:
                slab = state.raw[layer] = raw.new_empty((self.max_rows, 512))
            slab.index_copy_(0, destinations, raw.reshape(-1, 512).index_select(0, sources))

    def choose(self, batch):
        choices = getattr(batch, "_remnant_capture_choices", None)
        if choices is not None:
            return choices
        choices = {}
        if batch.rids and batch.forward_mode.is_decode():
            for row, (rid, position) in enumerate(
                zip(batch.rids, batch.positions.detach().cpu().tolist(), strict=True)
            ):
                if not self.accepts(rid):
                    continue
                request = self.request(rid)
                priority = sample_priority(rid, position)
                quota = int(rid[len("capture")])
                slot = len(request.candidates)
                if slot == quota:
                    slot = max(request.priorities, key=request.priorities.__getitem__)
                    if priority >= request.priorities[slot]:
                        continue
                request.priorities[slot] = priority
                request.candidates[slot] = {}
                choices[row] = (request, slot, position, rid)
        batch._remnant_capture_choices = choices
        return choices

    @staticmethod
    def selection(indices, length=None):
        indices = indices.flatten()
        width = indices.numel() if length is None else int(length)
        valid = (indices != -1) & (torch.arange(indices.numel(), device=indices.device) < width)
        return valid, indices[valid].to(torch.long)

    def observe(self, family, layer, batch, q, output, indices, scale, *,
                cache, heads, lengths=None, window=None, sink=None, lse=None):
        if self.family != family or not batch.rids or not any(map(self.accepts, batch.rids)):
            return
        for row, (request, slot, position, rid) in self.choose(batch).items():
            selection = indices[row].flatten()
            valid, admitted = self.selection(selection, None if lengths is None else lengths[row])
            record = {
                "position": position,
                "selection": selection.clone(),
                "valid": valid,
                "q": q[row].reshape(-1, q.shape[-1])[heads].clone(),
                "output": output[row][heads].clone(),
                "scale": float(scale),
            }
            if sink is not None:
                record["sink"] = sink[heads].clone()
            if lse is not None:
                record["lse"] = lse[row].flatten()[heads].clone()
            if self.owns(layer):
                physical = admitted.cpu().tolist()
                logical_positions = (
                    self.native_logical_positions(batch, row, position, physical)
                    if _NATIVE else [request.slots.get(loc, -1) for loc in physical]
                )
                if -1 in logical_positions:
                    raise RuntimeError(f"missing live {family} raw row for {rid}/{layer}")
                logical = host_indices(logical_positions, q.device)
                weight, eps, frequencies = batch._remnant_capture_constants[layer]
                record.update(
                    raw=(
                        self.native_pages.gather(layer, physical) if _NATIVE else
                        self.gather_pages(request, layer, logical_positions, q)
                        if _PREFIX else request.raw[layer].index_select(0, logical)
                    ),
                    logical=logical,
                    weight=weight.detach(),
                    eps=eps,
                )
                if family == "dsv4":
                    native, page_size = cache
                    swa_cache, swa_page_size, swa_indices, swa_lengths = window
                    swa_valid, swa_admitted = self.selection(swa_indices[row], swa_lengths[row])
                    record.update(
                        frequencies=frequencies.index_select(0, logical * 4),
                        query_frequency=frequencies[position].clone(),
                        native=native_v4_records(native, admitted, page_size),
                        swa=native_v4_records(swa_cache, swa_admitted, swa_page_size),
                        swa_selection=swa_indices[row].flatten().clone(),
                        swa_valid=swa_valid,
                    )
                elif self.audit:
                    record["native"] = cache.reshape(-1, cache.shape[-1])[admitted].view(torch.uint8)
            request.candidates[slot][layer] = record

    def release(self, rid, *, finish):
        state = self.requests.pop(rid, None)
        if state is None:
            if finish is not None and rid in self.invalid:
                self.invalid.remove(rid)
            return
        if not (_PREFIX or _NATIVE):
            for loc in state.slots:
                del self.owners[loc]
        if not state.candidates or not successful(rid, finish):
            reason = "no_decode_position" if finish == "stop" else finish or "retracted"
            path = self.root / rid / f"rank-{self.rank}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            diagnostic = {"status": reason}
            if _NATIVE:
                diagnostic.update(rank=self.rank, cached_tokens=state.cached_tokens,
                                  prefilled_tokens=state.prefilled_tokens,
                                  decode_tokens=state.decode_tokens)
            temp.write_text(json.dumps(diagnostic) + "\n")
            temp.replace(path)
            if finish is None:
                self.invalid.add(rid)
                if _MEASURE and self.measurement is not None:
                    self.measurement.retractions += 1
            return
        if any(set(layers) != set(self.layers) for layers in state.candidates.values()):
            raise RuntimeError(f"Native capture did not observe every layer for {rid}")
        host = {}
        copied_bytes = 0
        for slot, layers in state.candidates.items():
            host[slot] = {}
            for layer, record in layers.items():
                values = host[slot][layer] = {}
                for key, value in record.items():
                    if isinstance(value, torch.Tensor):
                        if value.device.type == "cpu":
                            values[key] = value
                            continue
                        cpu = torch.empty_like(value, device="cpu", pin_memory=True)
                        cpu.copy_(value, non_blocking=True)
                        value.record_stream(torch.cuda.current_stream(value.device))
                        values[key] = cpu
                        copied_bytes += value.numel() * value.element_size()
                    else:
                        values[key] = value
        event = torch.cuda.Event()
        event.record()
        started = time.monotonic()
        counts = dict(cached_tokens=state.cached_tokens, prefilled_tokens=state.prefilled_tokens,
                      decode_tokens=state.decode_tokens) if (_PREFIX or _NATIVE) else {}
        self.jobs.put((rid, host, event, copied_bytes, started, counts))
        if self.error is not None:
            raise RuntimeError("Native capture writer failed") from self.error

    def _write(self):
        while True:
            rid, data, event, copied_bytes, started, counts = self.jobs.get()
            enqueued = time.monotonic()
            try:
                event.synchronize()
                path = self.root / rid / f"rank-{self.rank}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp")
                torch.save(
                    {
                        "rank": self.rank, "rid": rid, "family": self.family, "slots": data,
                        "copied_bytes": copied_bytes, "queue_seconds": enqueued - started, "prefix_counts": counts,
                        "copy_wall_seconds": time.monotonic() - enqueued,
                    },
                    temporary,
                )
                temporary.replace(path)
            except Exception as error:
                self.error = error
            finally:
                self.jobs.task_done()


def release(rid, *, finish):
    if _CAPTURE is not None and capture_request(rid):
        _CAPTURE.release(rid, finish=finish)
