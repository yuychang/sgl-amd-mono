# SPDX-License-Identifier: Apache-2.0
"""One rank's host state for the Kimi-K3 launches: the scratch every launch
shares, the MoE task queue, the step epoch and the TP group's peer memory.

Mailbox tags carry the epoch the model bumps once a forward (``step_begin``,
which a CUDA graph captures), so no buffer is zeroed between steps. A launch's
own slot distinguishes it from the step's other launches.
"""

from __future__ import annotations

import torch

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.kimi_k3 import MAX_BLOCKS, MAX_ROWS


def scratch_windows(widths):
    """Disjoint views for layouts with different boundaries between tagged pairs and raw rows.

    The merged launches use the K2 layout followed by a fixed-capacity K1 layout.
    """
    from sgl_amd_mono.kimi_k3.gfx950 import kda_layer, layer
    from sgl_amd_mono.kimi_k3.gfx950.attention import kda, mla_pre

    windows = {}
    end = 0
    for rows in widths:
        for blocks in range(MAX_BLOCKS + 1):
            pre = kda.KdaPreBuild(rows, rows, blocks, False, rows + kda.CONV_W - 1)
            mla = mla_pre.MlaPreBuild(tokens=rows, nblocks=blocks)
            for kind, size in (
                (type(pre), kda.scratch_bytes(pre)),
                (type(mla), mla_pre.scratch_bytes(mla)),
                (layer.K2Build, kda_layer.scratch_alloc_bytes()),
            ):
                start = end
                end += (size + 255) // 256 * 256
                windows[kind, rows, blocks] = start, end
    return windows


class K3MonoRunner:
    """The device buffers every Kimi-K3 launch on this rank shares.

    Built once, outside any graph capture: the peer handshake allocates and
    runs a collective, and FlyDSL traces a kernel on its first launch.
    """

    def __init__(self, tp: int, rank: int, group, device, *, separate_widths=()) -> None:
        from sgl_amd_mono.kimi_k3.gfx950 import kda_layer, layer
        from sgl_amd_mono.kimi_k3.gfx950.stages import moe

        self.tp, self.rank, self.device = tp, rank, device
        # tests only: the wait to stall and how many launches to let
        # through first, compiled into this rank's build key
        self.fault_site, self.fault_after = guard.fault_injection(rank) or (0, 0)
        # The launches run one after another, so one buffer the widest of them
        # fits, then K2's tagged x rows, then the merged KDA layer's K1 half.
        self.scratch_bytes = (kda_layer.scratch_alloc_bytes() + 255) // 256 * 256
        # The hand-off mailboxes uncached, as GLM-5.3-Flash's: a consumer reads a
        # line at its home memory, not through the producer XCD's L2. A one-rank
        # peer buffer, never freed while the process lives (see PeerBuffer).
        windows = scratch_windows(separate_widths)
        total = max((end for _, end in windows.values()), default=self.scratch_bytes)
        self._scratch = PeerBuffer(total, group, rank, 1, device)
        storage = self._scratch.bytes
        storage.zero_()
        self.scratch = storage[: self.scratch_bytes]
        self._views = {key: storage[start:end] for key, (start, end) in windows.items()}
        # [the step epoch, the guard block (deadline, error words)]
        self.epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
        # The MoE launch's task queue. The layer launch takes none -- its ABI
        # has no queue -- and this is here for the kernel checks' MoE launch.
        self.queue = torch.zeros(moe.QUEUE_BYTES // 4, dtype=torch.int32, device=device)
        # past the two parity halves, the guard's flag word a rank, then K2's
        # sentinel regions. The kernel reads them at the same offsets, from the
        # same functions.
        self.peer = PeerBuffer(layer.peer_alloc_bytes(), group, rank, tp, device)
        layer.init_peer(self.peer.bytes)
        # One prefix buffer, not one a layer: the layers run in sequence.
        self.prefix = torch.empty(
            MAX_ROWS, layer.HIDDEN, dtype=torch.bfloat16, device=device
        )

    def set_deadline(self, seconds: float) -> None:
        """Every wait's deadline, below the server's watchdog timeout."""
        ticks = guard.deadline_ticks(seconds)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    def step_begin(self) -> None:
        """Once a forward, before its first launch (a graph captures it).

        Word 0 only: the rest of the buffer is the guard block.
        """
        self.epoch[0].add_(1)

    def scratch_for(self, key):
        if not self._views:
            return self.scratch
        return self._views[type(key), key.tokens, key.nblocks]

    def launch_args(self, key=None) -> dict:
        """The state every launch takes."""
        return {
            "scratch": self.scratch_for(key),
            "peers": self.peer.addresses,
            "rank": self.rank,
            "epoch": self.epoch,
        }

    def close(self) -> None:
        self.peer.close()
        if self._scratch is not None:
            self._scratch.close()
