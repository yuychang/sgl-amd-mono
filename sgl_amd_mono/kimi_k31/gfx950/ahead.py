"""Discardable hints. Only the router writes the IDs used by the current MoE."""

import os

import torch


WIDTHS = (96,)
ENABLED = os.environ.get("SGLANG_AMD_MONO_K31_EXPERT_AHEAD") == "1"


def enabled(rows, length, opt):
    return ENABLED and rows in WIDTHS and length == 6 and opt in (2457040076671, 33243365654399)


def schedule(rows):
    assert rows in WIDTHS
    ranks = [0] * 768
    offsets = [0] * 768
    unit = 28 * 8192
    strides = [6 * unit] * 768
    first = 2
    for index in range(144):
        ranks[112 + index], part = divmod(first * index, 6)
        offsets[112 + index] = part * unit
    used = first * 24
    pieces = [(rank, 3, part) for rank in range(used) for part in range(3)]
    for rank in range(used, 96):
        pieces.extend((rank, length, part) for length in (6, 3) for part in range(length))
    slots = [*range(256 + max(128, 2 * rows), 512), *range(608, 768)]
    for index, (rank, length, part) in zip(slots, pieces):
        ranks[index] = rank
        strides[index] = length * unit
        offsets[index] = part * unit
    return ranks, strides, offsets


class History:
    """One hint table per graph width. All construction and replay accesses are stream ordered."""

    def __init__(self, rows, weights, device):
        count = len(weights)
        ranks, strides, offsets = schedule(rows)
        bases = []
        for gate, _, down, _ in weights:
            assert gate.nbytes == 896 * 1376256 and down.nbytes == 896 * 688128
            bases.append([gate.data_ptr(), down.data_ptr()])
        self.storage = torch.zeros((count, rows * 16 + 1536), dtype=torch.int32, device=device)
        self.ids = self.storage[:, : rows * 16].view(count, rows, 16)
        self.address = self.storage[:, rows * 16 :].view(torch.int64)
        self.ranks = torch.tensor(ranks, dtype=torch.int64, device=device).expand(count, -1)
        self.strides = torch.tensor(strides, dtype=torch.int64, device=device)
        self.base = torch.tensor(bases, dtype=torch.int64, device=device).index_select(
            1, (self.strides == 688128).long()
        )
        self.base.add_(torch.tensor(offsets, dtype=torch.int64, device=device))
        self.counts = torch.empty((count, 896), dtype=torch.int32, device=device)
        self.freq = torch.empty_like(self.counts)
        self.order = torch.empty_like(self.counts, dtype=torch.int64)
        self.input = torch.empty((count, rows * 16), dtype=torch.int64, device=device)
        self.ones = torch.ones_like(self.input, dtype=torch.int32)
        self.choice = torch.empty_like(self.address)
        self.update()

    def update(self):
        self.input.copy_(self.ids.flatten(1)).clamp_(0, 895)
        self.counts.zero_().scatter_add_(1, self.input, self.ones)
        torch.sort(self.counts, stable=True, descending=True, out=(self.freq, self.order))
        torch.gather(self.order, 1, self.ranks, out=self.choice)
        torch.addcmul(self.base, self.choice, self.strides, out=self.address)
