# SPDX-License-Identifier: Apache-2.0
"""The bf16 GEMMs of a decode step that no fused launch holds: layer 0, the DSA front past the fused front's rows, the
exit of the last KDA run and the draft's qkv. With the bits of aiter's launches: the kernels (``tile``, ``band``) are
ports with the same machine code, and ``TILES`` is its tuned table for these shapes.

Where aiter runs its Triton kernel, (7168, 1536) up to 64 rows and (7168, 4224) at 17 to 32, these are full tiles too.
Triton adds K in one piece there, so the tile must (``Tile.one_piece``): parts of K are rounded to bf16 before they add.
"""

from __future__ import annotations

import functools
import logging
from typing import Optional

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from sgl_amd_mono.common.launch import _run_compiled
from sgl_amd_mono.common.precompile import compile_only
from sgl_amd_mono.kimi_k31.gfx950.gemm import band as band_mod
from sgl_amd_mono.kimi_k31.gfx950.gemm import tile as tile_mod
from sgl_amd_mono.kimi_k31.gfx950.gemm.band import Band
from sgl_amd_mono.kimi_k31.gfx950.gemm.tile import MAX_SPLIT_BLOCKS, Tile

logger = logging.getLogger(__name__)

# The function SGLang's GEMM routing takes the plugin with. Not in SGLANG_READS: an SGLang without it is refused.
HOOK = "set_plugin_gemm"
SGLANG_READS = {
    "srt/layers/quantization/unquant_hip.py": ("a16w16_into", "a16w16_tgemm"),
}

# (N, K) -> rows -> the tile. A row count takes its own entry, else the one at the next multiple of 16, else the one at
# the next power of two (``tile_for``).
TILES: dict[tuple[int, int], dict[int, Tile]] = {
    (1024, 7168): {  # draft qkv
        8: Tile(16, 32, 64, 8, 7, (1, 2, 1)),
        16: Tile(16, 32, 128, 8, 7, (1, 2, 1)),
        24: Tile(32, 32, 64, 8, 8, (2, 1, 1)),
        32: Tile(32, 32, 64, 7, 8, (2, 1, 1)),
        40: Tile(64, 32, 64, 8, 8, (4, 1, 1)),
        48: Tile(64, 32, 64, 8, 7, (2, 2, 1)),
        56: Tile(64, 32, 64, 5, 7, (2, 2, 1)),
        64: Tile(32, 32, 64, 9, 4, (2, 2, 1)),
        72: Tile(48, 64, 128, 3, 7, (1, 4, 1)),
        80: Tile(48, 64, 128, 3, 7, (1, 4, 1)),
        88: Tile(64, 64, 64, 6, 7, (2, 2, 1)),
        96: Tile(64, 32, 64, 6, 4, (4, 1, 1)),
        104: Tile(64, 32, 64, 8, 4, (4, 1, 1)),
        112: Tile(64, 32, 64, 6, 4, (2, 2, 1)),
        120: Tile(32, 64, 128, 4, 4, (2, 2, 1)),
        128: Tile(32, 64, 64, 6, 4, (2, 2, 1)),
    },
    (6288, 7168): {  # layer 0 in_proj
        8: Tile(16, 32, 128, 5, 1, (1, 2, 1), True),
        16: Tile(16, 32, 128, 5, 1, (1, 2, 1), True),
        32: Tile(32, 64, 128, 5, 2, (1, 4, 1), True),
        48: Tile(48, 64, 128, 3, 2, (1, 4, 1)),
        56: Tile(64, 128, 128, 3, 4, (2, 4, 1)),
        64: Tile(64, 128, 128, 3, 4, (2, 2, 1)),
        80: Tile(96, 128, 64, 4, 4, (2, 2, 1)),
        96: Tile(128, 128, 64, 4, 4, (4, 2, 1)),
        112: Tile(128, 128, 64, 3, 4, (2, 2, 2)),
        128: Tile(128, 128, 64, 4, 4, (2, 2, 1)),
    },
    (7168, 1536): {  # layer 0 o_proj
        8: Tile(16, 32, 64, 8, 1, (1, 2, 1)),
        16: Tile(16, 32, 128, 6, 1, (1, 2, 1)),
        32: Tile(32, 32, 64, 8, 1, (2, 2, 1)),
        40: Tile(32, 32, 64, 8, 1, (2, 2, 1)),
        48: Tile(32, 32, 64, 8, 1, (2, 2, 1)),
        64: Tile(32, 32, 64, 8, 1, (2, 2, 1)),
        72: Tile(64, 64, 64, 6, 1, (4, 2, 1)),
        128: Tile(64, 64, 64, 6, 1, (2, 4, 1)),
    },
    (1536, 128): {  # layer 0 forget gate
        8: Tile(16, 16, 64, 3, 1, (1, 1, 1)),
        16: Tile(16, 16, 64, 3, 1, (1, 1, 1)),
        32: Tile(16, 16, 64, 3, 1, (1, 1, 1)),
        48: Tile(16, 16, 64, 3, 1, (1, 1, 1)),
        54: Tile(16, 16, 64, 3, 1, (1, 1, 1)),
        56: Tile(16, 16, 64, 3, 1, (1, 1, 1)),
        64: Tile(16, 32, 64, 3, 1, (1, 1, 1)),
        80: Tile(16, 32, 64, 3, 1, (1, 1, 1)),
        96: Tile(16, 64, 64, 3, 1, (1, 2, 1)),
        112: Tile(16, 64, 64, 3, 1, (1, 2, 1)),
    },
    (8448, 7168): {  # layer 0 gate and up
        8: Tile(16, 96, 128, 4, 2, (1, 2, 1)),
        16: Tile(16, 96, 128, 3, 2, (1, 2, 1)),
        24: Tile(32, 128, 64, 4, 7, (2, 2, 1)),
        32: Tile(32, 96, 128, 4, 2, (1, 2, 2)),
        40: Tile(64, 128, 64, 2, 7, (4, 2, 1)),
        48: Tile(64, 128, 64, 3, 7, (2, 2, 1)),
        56: Tile(64, 128, 64, 3, 7, (2, 2, 1)),
        64: Tile(64, 96, 128, 4, 2, (2, 2, 1)),
        72: Tile(96, 128, 64, 2, 7, (2, 2, 1)),
        128: Tile(128, 96, 64, 2, 4, (2, 2, 1)),
    },
    (7168, 4224): {  # layer 0 down
        8: Tile(16, 32, 128, 6, 1, (1, 2, 1)),
        16: Tile(16, 32, 128, 6, 1, (1, 2, 2)),
        32: Tile(32, 32, 64, 8, 1, (2, 2, 1)),
        40: Tile(64, 64, 64, 5, 2, (2, 4, 1)),
        48: Tile(64, 96, 128, 3, 3, (4, 2, 1)),
        56: Tile(64, 96, 128, 3, 3, (2, 2, 1)),
        64: Tile(64, 64, 64, 6, 2, (4, 2, 1)),
        72: Tile(96, 96, 64, 3, 3, (2, 2, 1)),
        80: Tile(96, 64, 64, 5, 2, (2, 2, 1)),
        128: Tile(64, 64, 64, 6, 1, (4, 2, 1)),
    },
    (896, 3584): {  # last exit
        8: Tile(16, 32, 64, 8, 7, (1, 1, 1)),
        16: Tile(16, 32, 128, 5, 7, (1, 2, 1)),
        24: Tile(32, 32, 64, 9, 7, (2, 1, 1)),
        32: Tile(32, 32, 64, 9, 7, (1, 2, 1)),
        40: Tile(48, 32, 64, 7, 8, (1, 2, 1)),
        48: Tile(48, 32, 64, 6, 7, (1, 2, 1)),
        56: Tile(64, 32, 64, 8, 8, (4, 1, 1)),
        64: Tile(64, 32, 64, 7, 7, (2, 2, 1)),
        72: Tile(64, 64, 64, 4, 8, (2, 4, 1)),
        80: Tile(64, 32, 64, 8, 4, (4, 1, 1)),
        96: Tile(64, 32, 64, 6, 4, (4, 1, 1)),
        112: Tile(64, 32, 64, 6, 4, (4, 1, 1)),
        128: Tile(32, 32, 128, 4, 2, (2, 2, 1)),
    },
    (3808, 7168): {  # DSA front
        8: Tile(16, 64, 128, 4, 7, (1, 4, 1)),
        16: Tile(16, 64, 128, 3, 8, (1, 4, 1)),
        32: Tile(32, 64, 64, 4, 4, (2, 2, 1)),
        40: Tile(48, 64, 128, 3, 4, (1, 4, 1)),
        48: Tile(64, 128, 64, 4, 8, (2, 4, 1)),
        60: Tile(64, 128, 64, 5, 7, (2, 4, 1)),
        64: Tile(64, 128, 64, 6, 7, (2, 4, 1)),
        80: Tile(96, 64, 64, 4, 4, (2, 1, 2)),
        96: Tile(96, 64, 128, 3, 4, (2, 2, 2)),
        112: Tile(128, 128, 64, 3, 8, (4, 4, 1)),
        120: Tile(128, 128, 64, 4, 8, (4, 4, 1)),
        128: Tile(128, 64, 64, 6, 4, (4, 2, 1)),
    },
}
# The q_b of 24 layers, by the most rows. 97 and more rows are hipBLASLt's in aiter's table too.
BANDS: dict[tuple[int, int], dict[int, Band]] = {
    (22528, 1536): {
        48: Band(48, 96, 3, (1, 3), 0, True),
        64: Band(64, 96, 3, (2, 2), 2, True),
        96: Band(96, 96, 3, (2, 2), 2, False),
    },
}
DRAFT_SHAPES = ((1024, 7168),)
TARGET_SHAPES = tuple(s for s in (*TILES, *BANDS) if s not in DRAFT_SHAPES)
# rows the fused front leaves to these GEMMs
FRONT_SHAPES = {(3808, 7168), (22528, 1536)}
MIN_FRONT_ROWS = 33
# (weight, parts of K) pairs of one process: 24 fronts, 5 drafts, layer 0 and the last exit at up to 4 splits each
SPLIT_SLOTS = 192


def tile_for(n: int, k: int, m: int) -> Optional[Tile]:
    entries = TILES.get((n, k), {})
    fine = 1 << (m - 1).bit_length() if m < 16 else -(-m // 16) * 16
    return next(
        (entries[q] for q in (m, fine, 1 << (m - 1).bit_length()) if q in entries), None
    )


def band_for(n: int, k: int, m: int) -> Optional[Band]:
    entries = BANDS.get((n, k), {})
    return next((entries[most] for most in sorted(entries) if m <= most), None)


class Gemms:
    """The launches of one process, by (N, K, rows). A split launch counts its rounds in words of its own weight: no
    weight is multiplied twice at a time, on whatever stream."""

    def __init__(self, device):
        self.launches: dict[tuple[int, int, int], tuple] = {}
        self.slots: dict[tuple[int, int], int] = {}
        self.refused: set = set()
        self.taken: set = set()
        words = (SPLIT_SLOTS, MAX_SPLIT_BLOCKS)
        self.tickets = torch.zeros(words, dtype=torch.int64, device=device)
        self.signals = torch.zeros(words, dtype=torch.int32, device=device)

    def add(self, shapes, rows) -> int:
        """Build and compile every launch of ``shapes`` at ``rows``; how many are new. Outside any graph capture."""
        new = 0
        for n, k in shapes:
            for m in rows:
                if (n, k, m) in self.launches:
                    continue
                if (n, k) in FRONT_SHAPES and m < MIN_FRONT_ROWS:
                    continue
                x = torch.empty(1, k, dtype=torch.bfloat16, device=self.tickets.device)
                w = x.new_empty(1, k)
                out = x.new_empty(1, 1)
                if (tile := tile_for(n, k, m)) is not None:
                    if not tile.fits(m, n, k):
                        raise ValueError(f"{tile} does not fit {m} x {n} x {k}")
                    launch = tile_mod.build(tile)
                    args = self._tile_args(tile, x, w, out, 0)
                elif (band := band_for(n, k, m)) is not None:
                    tile, launch = None, band_mod.build(band, m, n, k)
                    args = _band_args(x, w, out)
                else:
                    continue
                compile_only(launch, args)
                self.launches[n, k, m] = (launch, tile)
                new += 1
        return new

    def _tile_args(self, tile, x, weight, out, slot):
        view = functools.partial(_view, lead=1)
        return (
            view(out),
            view(x),
            _view(weight.t(), lead=0),
            self.tickets[slot],
            self.signals[slot],
            tile.split_k,
        )

    def _slot(self, weight, split_k) -> int:
        key = (weight.data_ptr(), split_k)
        if key not in self.slots:
            if len(self.slots) == SPLIT_SLOTS:
                raise RuntimeError(f"more than {SPLIT_SLOTS} split GEMMs")
            self.slots[key] = len(self.slots)
        return self.slots[key]

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """``x`` @ ``weight``^T, into ``out`` if given; None leaves the GEMM to SGLang."""
        if x.dim() != 2 or weight.dim() != 2:
            return None
        key = (*weight.shape, x.shape[0])
        found = self.launches.get(key)
        if found is None:
            return None
        launch, tile = found
        if not _fits(x, weight, out, tile is None):
            if key not in self.refused:
                self.refused.add(key)
                logger.warning("monokernel: GEMM %s left to SGLang: its operands", key)
            return None
        if out is None:
            out = x.new_empty((x.shape[0], weight.shape[0]))
        if tile is None:
            args = _band_args(x, weight, out)
        else:
            slot = self._slot(weight, tile.split_k) if tile.split_k > 1 else 0
            args = self._tile_args(tile, x, weight, out, slot)
        _run_compiled(launch, *args, torch.cuda.current_stream())
        if key not in self.taken:
            self.taken.add(key)
            logger.info("monokernel: one launch runs the GEMM %s", key)
        return out


def _view(t, lead):
    return flyc.from_dlpack(t.detach()).mark_layout_dynamic(leading_dim=lead)


def _band_args(x, weight, out):
    return tuple(
        flyc.from_c_void_p(fx.BFloat16, t.data_ptr()) for t in (out, x, weight)
    )


def _fits(x, weight, out, contiguous) -> bool:
    """bf16 rows at 16-byte strides, as the DMA reads them, and a contiguous output."""
    tensors = (x, weight) if out is None else (x, weight, out)
    if any(t.dtype != torch.bfloat16 or t.data_ptr() % 16 for t in tensors):
        return False
    if any(t.stride(1) != 1 or t.stride(0) % 8 for t in (x, weight)):
        return False
    if contiguous and not (x.is_contiguous() and weight.is_contiguous()):
        return False
    return x.shape[1] == weight.shape[1] and (
        out is None
        or (out.is_contiguous() and out.shape == (x.shape[0], weight.shape[0]))
    )


_GEMMS: Optional[Gemms] = None


def refusal() -> Optional[str]:
    import sglang.srt.layers.quantization.unquant_hip as unquant_hip

    if not hasattr(unquant_hip, HOOK):
        return "sglang.srt.layers.quantization.unquant_hip takes no plugin GEMM"
    return None


def install(shapes, rows, device) -> int:
    """These shapes at these row counts run here from now on; how many launches that added."""
    import sglang.srt.layers.quantization.unquant_hip as unquant_hip

    global _GEMMS
    if (why := refusal()) is not None:
        raise RuntimeError(why)
    if _GEMMS is None:
        _GEMMS = Gemms(device)
    new = _GEMMS.add(shapes, rows)
    getattr(unquant_hip, HOOK)(_GEMMS)
    return new
