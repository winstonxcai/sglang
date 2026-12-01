"""Independent V4 physical SWA fixture shared by packed attention tests.

Author: Winston Cai.
"""

import torch


def _make_swa_cache(pages: int, page_size: int, device: torch.device) -> torch.Tensor:
    bytes_per_page = ((page_size * 584 + 575) // 576) * 576
    storage = torch.zeros((pages, bytes_per_page), dtype=torch.uint8, device=device)
    values = storage[:, : page_size * 576].view(pages, page_size, 576)
    rows = pages * page_size
    values[:, :, :448].copy_(
        (torch.arange(rows * 448, device=device) % 113 + 1)
        .to(torch.uint8)
        .view(pages, page_size, 448)
    )
    tail = torch.linspace(-0.25, 0.25, rows * 64, device=device)
    values[:, :, 448:576].copy_(
        tail.to(torch.bfloat16).view(torch.uint8).reshape(pages, page_size, 128)
    )
    storage[:, page_size * 576 : page_size * 584].fill_(127)
    return storage.as_strided((pages, page_size, 1, 584), (bytes_per_page, 584, 584, 1))
