# SPDX-License-Identifier: Apache-2.0
"""The small all-reduces and all-gathers of a K3.1 decode step between 8 GPUs, with the bits of aiter's (``coll.h``):
the sums of the embeddings, of layer 0 and of a KDA run's exit, the draft's fc gather and the logits gather."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Optional

import torch

WORLD = 8
# the widest decode step, and what its messages hold a row: [latent | shared] of a KDA run's exit, a rank's logits
MAX_ROWS = 144
SUM_COLS = 10752
# a slice of the draft's fc gather goes into the peers' inboxes, one of the logits stays with its rank for them to read
PUSH_COLS, PULL_COLS = 896, 20480
WAVE, HALVES, ROUNDS, PULL_BLOCKS = 64, 8, 3, 256
CLOCK_HZ = 100_000_000


def sources() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    shared = here.parent / "dcp8" / "device.h"
    return {p.name: p.read_text() for p in (shared, here / "coll.h", here / "coll.hip")}


@functools.cache
def ops():
    """``torch.ops`` of the launches, built at first use: never inside a graph capture."""
    from sgl_amd_mono.common.hip_ext import load
    from sgl_amd_mono.kimi_k31.gfx950.dcp8 import ARCH

    return load("sgl_amd_mono_k31_coll", sources(), ARCH)


def _positions(rows: int, cols: int, slices: int) -> int:
    """16-byte packs of a rank's share of ``rows`` rows, up to a whole wave."""
    return -(-rows * cols // (slices * HALVES * WAVE)) * WAVE


class Inbox:
    """A sentinel inbox on every rank, all ones, for messages of up to ``positions`` packs from each peer."""

    def __init__(self, positions: int, copies: int, group, rank: int, device) -> None:
        from sgl_amd_mono.common.peer import PeerBuffer

        self.positions = positions
        self.memory = PeerBuffer(
            copies * ROUNDS * WORLD * positions * 16, group, rank, WORLD, device
        )
        self.memory.bytes.fill_(255)
        self.addresses = self.memory.addresses.cpu()
        self.rounds = torch.zeros(positions // WAVE, dtype=torch.int32, device=device)


class Export:
    """A rank's slice for its peers to read, twice, and the flags they raise here."""

    def __init__(self, positions: int, group, rank: int, device) -> None:
        from sgl_amd_mono.common.peer import PeerBuffer

        self.positions = positions
        self.memory = PeerBuffer(2 * positions * 16, group, rank, WORLD, device)
        self.flags = PeerBuffer(WORLD * PULL_BLOCKS * 4, group, rank, WORLD, device)
        self.addresses = self.memory.addresses.cpu(), self.flags.addresses.cpu()
        self.epochs = torch.zeros(PULL_BLOCKS, dtype=torch.int32, device=device)


class Collectives:
    """The launches and their memory. Building it is collective over ``group``, a CPU group of the ranks. All its calls
    come in one order, the same on every rank, on one stream. A call returns None for what it does not take."""

    def __init__(
        self, group, rank: int, device, *, deadline_s: float, rows: int = MAX_ROWS
    ) -> None:
        import torch.distributed as dist

        self.rank, self.rows = rank, rows
        self.ticks = int(deadline_s * CLOCK_HZ)
        self.sums = Inbox(_positions(rows, SUM_COLS, WORLD), 2, group, rank, device)
        self.pushed = Inbox(_positions(rows, PUSH_COLS, 1), 1, group, rank, device)
        self.pulled = Export(_positions(rows, PULL_COLS, 1), group, rank, device)
        ops()
        # a peer's first data must not meet an inbox that is still being filled with ones
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    @property
    def nbytes(self) -> int:
        held = (
            self.sums.memory,
            self.pushed.memory,
            self.pulled.memory,
            self.pulled.flags,
        )
        return sum(m.bytes.numel() for m in held)

    def all_reduce(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """The ranks' bf16 sum of ``x`` [rows, cols], the same bits on every rank."""
        packs = x.numel() // HALVES
        if not _takes(x) or packs % WORLD or packs // WORLD > self.sums.positions:
            return None
        if x.shape[0] > self.rows:
            return None
        y = torch.empty_like(x)
        ops().sum(
            x, y, self.sums.addresses, self.sums.rounds, self.sums.positions, self.rank, self.ticks
        )  # fmt: skip
        return y

    def all_gather(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """[rows, WORLD * cols]: the ranks' ``x`` [rows, cols] side by side."""
        if not _takes(x) or x.shape[0] > self.rows or x.shape[1] % HALVES:
            return None
        packs = x.numel() // HALVES
        if x.shape[1] > PUSH_COLS:
            memory = self.pulled
        else:
            memory = self.pushed
        if packs > memory.positions:
            return None
        y = x.new_empty((x.shape[0], WORLD * x.shape[1]))
        if memory is self.pulled:
            ops().pull(
                x, y, *memory.addresses, memory.epochs, memory.positions, self.rank, self.ticks
            )  # fmt: skip
        else:
            ops().push(
                x, y, memory.addresses, memory.rounds, memory.positions, self.rank, self.ticks
            )  # fmt: skip
        return y


def _takes(x: torch.Tensor) -> bool:
    return (
        x.dim() == 2
        and x.numel() > 0
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )
