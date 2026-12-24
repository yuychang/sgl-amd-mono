# SPDX-License-Identifier: Apache-2.0
"""SGLANG_AMD_MONO_K31_OWN=gather,norm,gemm,coll: parts of a step this package takes from aiter, with the same bits.
Off until served. No kernel imports this module: its sources are not in their cache keys.

gather  the peer memory of SGLang's all-gather of a KDA run's exit stream (``spec._own_gather``)
norm    the plain RMSNorms of the target and the draft (``gfx950.rmsnorm``)
gemm    the bf16 GEMMs of a decode step outside the fused launches (``gfx950.gemm``)
coll    the small sums and gathers over the TP group: embeddings, layer 0, a KDA run's exit, draft fc, logits
        (``gfx950.coll``)"""

import os

PARTS = ("gather", "norm", "gemm", "coll")
OWN = tuple(filter(None, os.environ.get("SGLANG_AMD_MONO_K31_OWN", "").split(",")))
if not set(OWN) <= set(PARTS):
    raise ValueError(f"SGLANG_AMD_MONO_K31_OWN={','.join(OWN)}: one or more of {PARTS}")
