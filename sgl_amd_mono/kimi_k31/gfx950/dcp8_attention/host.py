# SPDX-License-Identifier: Apache-2.0
"""Host side of the DCP8 attentions with a row's heads apart: the widths each serves and what SGLang's DSA backend calls in
place of its MXFP8 launch and its attention. They write its bytes, and nothing in them waits for another rank."""

from __future__ import annotations

import logging
import os
from typing import Callable, Optional

import torch

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.kimi_k31.gfx950 import dcp8_attention

logger = logging.getLogger(__name__)

# SGLANG_AMD_MONO_K31_ATTENTION_APART=48-108: the row counts that take ``attention.hip``, both ends included; unset, none
# does. SGLANG_AMD_MONO_K31_ATTENTION_ROLES=36-108: the same for ``roles.hip``, 3 us a launch faster, which is asked first.
# Under 32 rows SGLang splits a row's keys, which sums in another order: there these are not its bytes.
ENV = "SGLANG_AMD_MONO_K31_ATTENTION_APART"
ROLES_ENV = "SGLANG_AMD_MONO_K31_ATTENTION_ROLES"

# attention.hip's shapes: heads, the 16 of them a wave holds, latent, RoPE channels, KV row bytes
HEADS, WAVE_HEADS, LATENT, ROPE, KV_BYTES = 96, 16, 512, 64, 656
# past it a row has one block again, as in SGLang's own kernel
MAX_ROWS = BLOCKS // 2


def served_widths(widths, tokens: int, limits: Optional[str] = None, env: str = ENV) -> tuple[int, ...]:
    """The routed widths a verify step of ``tokens`` rows a request has, within ``limits`` ("lo-hi", from ``env``)."""
    limits = os.environ.get(env, "") if limits is None else limits
    if not limits:
        return ()
    lo, hi = (int(x) for x in limits.split("-"))
    if not 0 < lo <= hi <= MAX_ROWS:
        raise ValueError(f"{env}={limits}: rows from 1 to {MAX_ROWS}")
    return tuple(sorted({w for w in widths if lo <= w <= hi and w % tokens == 0}))


def groups_of(rows: int) -> int:
    """The most blocks a row's heads fit on with a block a compute unit: whole waves of heads on each."""
    waves = HEADS // WAVE_HEADS
    return next(g for g in range(waves, 0, -1) if waves % g == 0 and g * rows <= BLOCKS)


class HeadsApart:
    """The launch at the row counts ``widths``; a step of another leaves None."""

    how = ""

    def __init__(self, widths, device: torch.device) -> None:
        self.widths = frozenset(widths)
        for rows in {groups_of(w): w for w in sorted(self.widths)}.values():
            self._warm_up(rows, device)
        logger.info(
            "monokernel: the DSA sparse attention of %s verify rows runs in one launch, a row's heads on %s "
            "compute units%s",
            sorted(self.widths),
            "/".join(map(str, sorted({groups_of(w) for w in self.widths}))),
            self.how,
        )

    @staticmethod
    def _launch(*args) -> None:
        dcp8_attention.ops().attend(*args)

    def _warm_up(self, rows: int, device: torch.device) -> None:
        """One launch on zeros: every slot is KV row 0, one key a row."""

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        got = self.attend(
            q_nope=zeros(rows, HEADS, LATENT),
            q_rope=zeros(rows, HEADS, ROPE),
            kv=zeros(1, 1, KV_BYTES, dtype=torch.uint8),
            slots=zeros(rows, WAVE_HEADS, dtype=torch.int32),
            lens=torch.ones(rows, dtype=torch.int32, device=device),
            sm_scale=1.0,
        )
        assert got is not None, rows

    def attend(
        self, *, q_nope, q_rope, kv, slots, lens, sm_scale
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """(o [rows, 96, 512] bf16, natural-log lse [rows, 96]), or None: not a step this takes."""
        rows = q_nope.shape[0]
        if (
            rows not in self.widths
            or tuple(q_nope.shape[1:]) != (HEADS, LATENT)
            or q_nope.dtype != torch.bfloat16
            or kv.shape[-1] * kv.element_size() != KV_BYTES
            # the kernel addresses the KV rows with 32-bit byte offsets
            or kv.numel() * kv.element_size() > 0x7FFFFFFF
        ):
            return None
        out = torch.empty((rows, HEADS, LATENT), dtype=torch.bfloat16, device=q_nope.device)
        lse = torch.empty((rows, HEADS), dtype=torch.float32, device=q_nope.device)
        self._launch(
            q_nope, q_rope, kv.view(torch.uint8).view(-1, KV_BYTES), slots, lens, out, lse, sm_scale, groups_of(rows),
        )  # fmt: skip
        return out, lse


class Roles(HeadsApart):
    """The same bytes with a head's work on several waves of its block (``roles.hip``)."""

    how = ", the work of a head on several waves"

    @staticmethod
    def _launch(*args) -> None:
        dcp8_attention.ops().attend_roles(*args)


def install(widths, tokens: int, device: torch.device, attend: Callable) -> Callable:
    """The launches the environment asks for ahead of ``attend``: ``roles.hip``, then ``attention.hip``, then that."""
    launches = [
        launch(rows, device).attend
        for env, launch in ((ROLES_ENV, Roles), (ENV, HeadsApart))
        if (rows := served_widths(widths, tokens, env=env))
    ]
    return first_of(*launches, attend) if launches else attend


def first_of(*attends: Callable) -> Callable:
    """The first answer that is not None: what SGLang gets where several launches share its one hook."""

    def attend(**step):
        return next((out for a in attends if (out := a(**step)) is not None), None)

    return attend
