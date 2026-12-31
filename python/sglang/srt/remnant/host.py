"""HiCache (L2 host memory) for pruned rows: it stores the bytes of the device's rows.

Rows of one width go through native's MHA host pool, described by their stored size. A global
budget and Attune can keep another count in each layer; such a cache gets one native host pool per row width.

Author: Winston Cai.
"""

import msgspec
import torch

from sglang.srt.mem_cache.device_pool_info import KVBuffers, MHABufferInfo
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

COPY_BYTES = 128


def pruned_buffer_info(info: MHABufferInfo, head_num: int) -> MHABufferInfo:
    """A pruned pool's buffers for host assembly, with stored bytes as the head dimension.

    With layers of several widths, that is the widest one; `MixedRowPoolHost` reads the buffers.
    """
    width = max((buffer.shape[-1] for buffer in info.buffers.k), default=info.head_dim)
    return msgspec.structs.replace(
        info, head_num=head_num, head_dim=width, v_head_dim=width
    )


def _tokens_per_row(row_bytes: int, page_size: int) -> int:
    """Tokens to copy as one row, so that native's fast load kernel can take it.

    That kernel copies 128 bytes at a time. Qwen4's 192-byte rows would fall to one that is
    five times slower.
    """
    tokens = 1
    while row_bytes * tokens % COPY_BYTES and page_size % (2 * tokens) == 0:
        tokens *= 2
    return tokens


def _pick(pointers: torch.Tensor, layers: list[int]) -> torch.Tensor:
    # CUDA has no indexing for uint64.
    return pointers.view(torch.int64)[layers].view(pointers.dtype)


def _layers_of(
    info: MHABufferInfo, layers: list[int], width: int, tokens: int
) -> MHABufferInfo:
    """Layers of one row width, with `tokens` tokens in each row."""
    buffers, heads = info.buffers, info.head_num * tokens
    return msgspec.structs.replace(
        info,
        head_num=heads,
        head_dim=width,
        v_head_dim=width,
        buffers=KVBuffers(
            k=tuple(buffers.k[layer].view(-1, heads, width) for layer in layers),
            v=tuple(buffers.v[layer].view(-1, heads, width) for layer in layers),
            k_data_ptrs=_pick(buffers.k_data_ptrs, layers),
            v_data_ptrs=_pick(buffers.v_data_ptrs, layers),
            layout=buffers.layout,
        ),
    )


class MixedRowPoolHost(HostKVCache):
    """Host pool of layers whose rows differ in width: one native pool per width.

    The parts have the same slots, which this pool hands out.
    """

    def __init__(
        self,
        buffer_info: MHABufferInfo,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
        *,
        device_capacity_tokens: int,
        start_layer: int,
        end_layer: int,
        draft_buffer_infos=(),
        write_back_staging=None,
        pool_label: str = "kv",
        host_token_capacity: int | None = None,
        io_backend: str = "kernel",
    ):
        assert not draft_buffer_infos and write_back_staging is None
        groups: dict[int, list[int]] = {}
        for layer, buffer in enumerate(buffer_info.buffers.k):
            groups.setdefault(buffer.shape[-1], []).append(layer)
        self._row_tokens = [
            _tokens_per_row(
                buffer_info.head_num * width * buffer_info.dtype.itemsize, page_size
            )
            for width in groups
        ]
        self._part_infos = [
            _layers_of(buffer_info, layers, width, tokens)
            for (width, layers), tokens in zip(groups.items(), self._row_tokens)
        ]
        # Device layer -> its part and its place in it.
        self._places = {
            layer: (part, index)
            for part, layers in enumerate(groups.values())
            for index, layer in enumerate(layers)
        }
        self._part_options = dict(
            layout=layout,
            pin_memory=pin_memory,
            device=device,
            allocator_type=allocator_type,
            start_layer=start_layer,
            end_layer=end_layer,
            io_backend=io_backend,
        )
        self.parts: list[MHATokenToKVPoolHost] = []
        self._transfer_device = buffer_info.device
        self.head_num = buffer_info.head_num
        self.layer_num = self.target_layer_num = len(buffer_info.buffers.k)
        super().__init__(
            dtype=buffer_info.dtype,
            device_capacity_tokens=device_capacity_tokens,
            size_per_token=self.get_size_per_token(),
            start_layer=start_layer,
            end_layer=end_layer,
            host_to_device_ratio=host_to_device_ratio,
            host_size=host_size,
            page_size=page_size,
            layout=layout,
            pin_memory=pin_memory,
            device=device,
            allocator_type=allocator_type,
            pool_label=pool_label,
            host_token_capacity=host_token_capacity,
        )
        self.can_use_write_back_jit = all(p.can_use_write_back_jit for p in self.parts)

    def get_size_per_token(self):
        return sum(
            buffer[0].nbytes // tokens
            for info, tokens in zip(self._part_infos, self._row_tokens)
            for buffer in (*info.buffers.k, *info.buffers.v)
        )

    def get_ksize_per_token(self):
        return self.get_size_per_token() // 2

    def init_kv_buffer(self):
        for info, tokens in zip(self._part_infos, self._row_tokens):
            self.parts.append(
                MHATokenToKVPoolHost(
                    info,
                    host_to_device_ratio=0,
                    host_size=0,
                    page_size=self.page_size // tokens,
                    device_capacity_tokens=self.device_capacity_tokens // tokens,
                    pool_label=f"{self.pool_label}, {info.head_dim}-byte vectors",
                    host_token_capacity=self.size // tokens,
                    **self._part_options,
                )
            )

    def destroy(self):
        for part in self.parts:
            part.destroy()
        super().destroy()

    def get_hybrid_pool_buffer(self):
        return [buffer for p in self.parts for buffer in p.get_hybrid_pool_buffer()]

    def _rows(self, token_indices: torch.Tensor, part: int) -> torch.Tensor:
        """Slots of whole pages, as HiCache moves them, in rows of that part."""
        tokens = self._row_tokens[part]
        return token_indices if tokens == 1 else token_indices[::tokens] // tokens

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ) -> None:
        assert not is_draft
        if layer_id not in self._places:
            return
        part, index = self._places[layer_id]
        self.parts[part].load_to_device_per_layer(
            device_pool,
            self._rows(host_indices, part),
            self._rows(device_indices, part),
            index,
            io_backend,
        )

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ) -> None:
        for number, part in enumerate(self.parts):
            # Each part picks its kernel by itself, but all get the indices of this pool's.
            assert part.can_use_write_back_jit == self.can_use_write_back_jit
            part.backup_from_device_all_layer(
                device_pool,
                self._rows(host_indices, number),
                self._rows(device_indices, number),
                io_backend,
            )

    def _storage_unsupported(self, *args, **kwargs):
        raise NotImplementedError("pruned rows have no storage (L3) pages")

    get_data_page = get_dummy_flat_data_page = _storage_unsupported
    set_from_flat_data_page = get_page_buffer_meta = _storage_unsupported
