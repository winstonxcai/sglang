"""Opt-in observations of Native sparse attention for offline selector training.

Author: Winston Cai.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch

_ROOT = os.getenv("REMNANT_NATIVE_CAPTURE_DIR")
_CAPTURE = None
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
    candidates: dict[int, dict[int, dict]] = field(default_factory=dict)
    priorities: dict[int, int] = field(default_factory=dict)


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

    def finish(self, timing, requests):
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.pending.append((*timing, end))
        self.minimum_free = min(self.minimum_free, torch.cuda.mem_get_info()[0])
        self.peak_active = max(self.peak_active, len(requests))
        self.peak_raw_bytes = max(self.peak_raw_bytes, sum(
            slab.numel() * slab.element_size()
            for request in requests.values() for slab in request.raw.values()
        ))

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
        observer.measurement.finish(timing, observer.requests)


def flush():
    if _CAPTURE is not None and _CAPTURE.measurement is not None:
        _CAPTURE.measurement.write(_CAPTURE.root, _CAPTURE.rank)
        _CAPTURE.measurement = None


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
        self.requests = {}
        self.owners = {}
        self.invalid = set()
        self.measurement = None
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
            if len(self.requests) >= self.max_active:
                raise RuntimeError("Native capture admission exceeded the raw GPU buffer budget")
            self.requests[rid] = Request()
        return self.requests[rid]

    def owns(self, layer):
        if layer not in self.layers:
            raise ValueError(f"unexpected {self.family} capture layer {layer}")
        return self.audit or (self.layers.index(layer) % 4 == self.rank)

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
            if owner is not None and owner != rid:
                raise RuntimeError(f"Native capture detected live slot sharing: {loc}")
            previous = request.slots.setdefault(loc, logical)
            if previous != logical:
                raise RuntimeError(f"Native capture slot changed position during {rid}")
            self.owners[loc] = rid
            sources, destinations = groups.setdefault(rid, ([], []))
            sources.append(row)
            destinations.append(logical)
        result = {
            rid: (host_indices(src, locations.device), host_indices(dst, locations.device))
            for rid, (src, dst) in groups.items()
        }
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
        for rid, (sources, destinations) in self.map_writes(batch, family, locations, plan).items():
            state = self.requests[rid]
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
                logical_positions = [request.slots.get(loc, -1) for loc in physical]
                if -1 in logical_positions:
                    raise RuntimeError(f"missing live {family} raw row for {rid}/{layer}")
                logical = host_indices(logical_positions, q.device)
                weight, eps, frequencies = batch._remnant_capture_constants[layer]
                record.update(
                    raw=request.raw[layer].index_select(0, logical),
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
        for loc in state.slots:
            del self.owners[loc]
        if not state.candidates or finish != "stop":
            reason = "no_decode_position" if finish == "stop" else finish or "retracted"
            path = self.root / rid / f"rank-{self.rank}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps({"status": reason}) + "\n")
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
        self.jobs.put((rid, host, event, copied_bytes, started))
        if self.error is not None:
            raise RuntimeError("Native capture writer failed") from self.error

    def _write(self):
        while True:
            rid, data, event, copied_bytes, started = self.jobs.get()
            enqueued = time.monotonic()
            try:
                event.synchronize()
                path = self.root / rid / f"rank-{self.rank}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp")
                torch.save(
                    {
                        "rank": self.rank, "rid": rid, "family": self.family, "slots": data,
                        "copied_bytes": copied_bytes, "queue_seconds": enqueued - started,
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
