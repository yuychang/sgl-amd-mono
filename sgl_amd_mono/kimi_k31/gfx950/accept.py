from pathlib import Path

import torch

from sgl_amd_mono.common.hip_ext import load
from sgl_amd_mono.kimi_k31.gfx950.dcp8 import ARCH


class PackAccept:
    def __init__(self, device):
        code = Path(__file__).with_suffix(".hip").read_text()
        self.run = load("sgl_amd_mono_k31_accept", {"accept.hip": code}, ARCH).pack_accept
        self.empty = torch.empty(0, device=device)

    def __call__(self, *, correct, trim, prefix, draft, bonus, partials, interval):
        rows = correct.numel()
        lengths = correct.new_empty(rows, dtype=torch.int32)
        trims = torch.empty_like(lengths)
        next_lens = prefix.new_empty(rows)
        tokens = draft.new_empty((rows, 6), dtype=torch.int64)
        last = tokens.new_empty(rows)
        track = tokens.new_empty(rows)
        if partials is not None:
            bonus = torch.empty_like(bonus, memory_format=torch.contiguous_format)
        self.run(
            correct, trim, prefix, draft, bonus, *(partials or (self.empty, self.empty)),
            interval, lengths, trims, next_lens, tokens, last, track,
        )
        return bonus, lengths, trims, next_lens, tokens, last, track if interval else None
