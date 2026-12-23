# SPDX-License-Identifier: Apache-2.0
"""The one-launch DCP8 sparse attention's host side (the kernel: ``sparse_partial``): the widths it
serves, its build, and what SGLang's DSA backend calls in place of its three launches."""

import inspect
import logging
from typing import Optional

import torch

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_partial as sp

logger = logging.getLogger(__name__)

# ``dsa_backend_hip.forward_triton_dcp_partial`` calls this attribute of the attention where it is set.
# Not in SGLANG_READS: an SGLang without it is refused at build (``refusal``), not an error.
HOOK = "_mono_sparse_partial"
DCP_SIZE = 8  # the kernel's key runs hold a rank's share of the top 2048 at this size
SGLANG_READS = {
    "srt/layers/attention/dsa/dsa_backend_hip.py": ("forward_triton_dcp_partial",),
    "srt/models/deepseek_v2.py": ("attn_mqa_for_dcp_decode",),
}


def refusal(attentions, dcp_size: int) -> Optional[str]:
    """Why these DSA attentions cannot run it, or None. Every rank answers alike: it reads the source
    and the configuration only. The launch waits on no peer either."""
    from sglang.srt.layers.attention.dsa.dsa_backend_hip import (
        forward_triton_dcp_partial,
    )

    if f'"{HOOK}"' not in inspect.getsource(forward_triton_dcp_partial):
        return "this SGLang's DSA backend takes no plugin attention under DCP"
    if dcp_size != DCP_SIZE:
        return f"DCP size {dcp_size}, the launch is laid out for {DCP_SIZE}"
    if not attentions:
        return "no DSA layer"
    return None


def served_widths(widths, tokens: int) -> tuple[int, ...]:
    """The routed widths a verify step of ``tokens`` rows a request has and the kernel takes."""
    return tuple(sorted({w for w in widths if w % tokens == 0 and sp.supported(w)}))


class SparsePartial:
    """One rank's launches, one a width, on one hand-off buffer. Built once, outside any graph
    capture: the warm-up compiles. A step of another width keeps SGLang's launches."""

    def __init__(self, runner, widths) -> None:
        self.runner = runner
        self.keys = {
            rows: sp.SparsePartialBuild(
                rows=rows, fault_site=runner.fault_site, fault_after=runner.fault_after
            )
            for rows in widths
        }
        self.scratch = PeerBuffer(
            sp.scratch_bytes(), None, runner.rank, 1, runner.device
        )
        # the only reset of the kernel's launch counters: a failed wait ends the process, and an aborted
        # step leaves them equal, since a launch that was queued runs to its end
        self.scratch.bytes.zero_()
        self._declined, self._seen = False, set()
        for rows in self.keys:
            self._warmup(rows)
        self._seen.clear()
        logger.info(
            "monokernel: the DSA sparse attention of %s verify rows runs in one launch (%.1f MiB of "
            "hand-off buffer); other widths keep SGLang's",
            list(self.keys),
            sp.scratch_bytes() / 2**20,
        )

    def install(self, attentions) -> None:
        """On the module a DCP decode step calls: ``attn_mqa`` serves DCP 1 and the prefill."""
        for attn in attentions:
            attn.attn_mqa_for_dcp_decode.__dict__[HOOK] = self.attend

    def _warmup(self, rows: int) -> None:
        """One launch on zeros: every slot is KV row 0, one key a row."""

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=self.runner.device)

        got = self.attend(
            q_nope=zeros(rows, sp.HEADS, sp.LAT),
            q_rope=zeros(rows, sp.HEADS, sp.ROPE),
            kv=zeros(1, 1, sp.KV_BYTES, dtype=torch.uint8),
            slots=zeros(rows, sp.TOPK, dtype=torch.int32),
            lens=torch.ones(rows, dtype=torch.int32, device=self.runner.device),
            sm_scale=1.0,
        )
        assert got is not None, rows

    def attend(
        self, *, q_nope, q_rope, kv, slots, lens, sm_scale
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """(o [rows, 96, 512] bf16, natural-log lse [rows, 96]), or None: not a width built here."""
        rows = q_nope.shape[0]
        key = self.keys.get(rows)
        if key is None:
            return None
        if (
            tuple(q_nope.shape[1:]) != (sp.HEADS, sp.LAT)
            or tuple(slots.shape) != (rows, sp.TOPK)
            or kv.shape[-1] != sp.KV_BYTES
            or kv.element_size() != 1
        ):
            if not self._declined:
                self._declined = True
                logger.warning(
                    "monokernel: SGLang's sparse attention runs at %d rows: query %s, slots %s, KV %s %s",
                    rows, tuple(q_nope.shape), tuple(slots.shape), tuple(kv.shape), kv.dtype,
                )  # fmt: skip
            return None
        if rows not in self._seen:
            self._seen.add(rows)
            logger.info("monokernel: the one-launch sparse attention took %d rows", rows)
        out = torch.empty(
            (rows, sp.HEADS, sp.LAT), dtype=torch.bfloat16, device=q_nope.device
        )
        lse = torch.empty((rows, sp.HEADS), dtype=torch.float32, device=q_nope.device)
        sp.sparse_partial_launch(
            key, q_nope=q_nope, q_rope=q_rope, kv=kv, slots=slots, lens=lens, out=out, lse=lse,
            sm_scale=sm_scale, scratch=self.scratch.bytes, words=self.runner.epoch,
        )  # fmt: skip
        return out, lse
