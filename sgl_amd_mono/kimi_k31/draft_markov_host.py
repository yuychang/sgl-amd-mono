# SPDX-License-Identifier: Apache-2.0
"""The one-launch Markov block's host side (the kernel: ``gfx950/draft_markov``): what it takes,
its build, and the walker SGLang's folded draft sampler calls in place of its step kernels.

``draft.py`` puts ``walker_factory``'s result on the draft model under ``HOOK``; SGLang calls it
once the Markov head has its vocab shard, before any graph capture, on every rank alike."""

import inspect
import logging
from typing import Optional

import torch
import torch.distributed as dist

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.precompile import compile_only
from sgl_amd_mono.kimi_k3.gfx950.stages.wfmt import tile_bf16
from sgl_amd_mono.kimi_k31.gfx950 import draft_markov as dm

logger = logging.getLogger(__name__)

# Not in SGLANG_READS: an SGLang that never calls it leaves the switch without effect, and
# ``draft.py`` says so at attach (``sglang_calls_it``).
HOOK = "_mono_markov_walker"
SGLANG_READS = {
    "srt/models/dspark.py": (
        "VanillaMarkov",
        "_bias_is_w2_gemv",
        "_w2_rows",
        "markov_w1",
        "markov_w2",
        "step_logits_activation",
        "step_softcap",
        "step_vocab_limit",
        "vocab_shard",
    ),
    "srt/runtime_context.py": ("get_exec",),
    "srt/arg_groups/fields/exec_.py": ("cuda_graph_config",),
    "srt/model_executor/cuda_graph_config.py": ("decode", "bs"),
    "srt/speculative/dspark_components/dspark_draft_sampler.py": ("DsparkDraftSampler",),
}


def sglang_calls_it() -> bool:
    from sglang.srt.speculative.dspark_components.dspark_draft_sampler import DsparkDraftSampler

    return f'"{HOOK}"' in inspect.getsource(inspect.getmodule(DsparkDraftSampler))


def refusal(model, rank: int, *, gamma, greedy_draft, sharded_accept, estimator) -> Optional[str]:
    """Why this rank cannot run the draft's Markov block in one launch, or None."""
    from sglang.srt.models.dspark import VanillaMarkov

    head = model.markov_head
    if not isinstance(head, VanillaMarkov) or not head._bias_is_w2_gemv():
        return f"the {type(head).__name__} step bias is not W2 W1[prev]"
    if greedy_draft or not sharded_accept or estimator:
        return "the accept does not read this rank's shard of the step logits alone"
    if head.step_logits_activation or head.step_softcap or head.step_vocab_limit:
        return "the step logits have an activation, a softcap or a vocab limit"
    if not 1 <= gamma <= dm.MAX_STEPS:
        return f"{gamma} draft steps"
    shard, rows = head.vocab_shard, head._w2_rows
    if shard is None or (shard.start, shard.width) != (rank * dm.WIDTH, dm.WIDTH):
        return "the vocab is not in 8 shards of 20480 tokens"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return f"the Markov weights are {w1.dtype} and {w2.dtype}"
    if tuple(w1.shape) != (dm.WIDTH * dm.TP, dm.RANK) or w2.shape[1] != dm.RANK:
        return f"the Markov weights are {tuple(w1.shape)} and {tuple(w2.shape)}"
    if not w1.is_contiguous() or w1.data_ptr() % 16 or rows.stop > w2.shape[0]:
        return "the Markov weights' layout"
    return None


def _capture_sizes() -> frozenset[int]:
    """The batch sizes this server captures a decode or verify graph for."""
    from sglang.srt.runtime_context import get_exec

    graph = get_exec().graph.cuda_graph_config
    return frozenset(graph.decode.bs or ()) if graph is not None else frozenset()


def _agreed(why: Optional[str], group) -> Optional[str]:
    """The first rank's reason, or None where no rank has one."""
    whys = [None] * dist.get_world_size(group)
    dist.all_gather_object(whys, why, group=group)
    return next((why for why in whys if why is not None), None)


class MarkovWalk:
    """SGLang's walker interface (``MarkovWalker``) on one launch. Built outside any capture: the
    exchange buffer's handshake is collective and every batch size compiles here."""

    vocab = dm.WIDTH  # the step logits it keeps are this rank's shard
    weight_error = (
        "Online weight updates are not supported with SGLANG_AMD_MONO_K31_DRAFT_MARKOV: the draft "
        "walks a tiled copy of the Markov head made at startup."
    )

    def __init__(
        self, head, *, gamma, max_bs, noise, rank, group, deadline_s, capture_sizes=frozenset()
    ) -> None:
        device = head.markov_w1.weight.device
        self.gamma, self.max_bs = gamma, min(max_bs, dm.MAX_ROWS)
        self.noise, self.rank = noise, rank
        self.uncaptured = {bs for bs in capture_sizes if self.supports(bs)}
        self.captured: set[int] = set()
        self.w1 = head.markov_w1.weight.detach()
        self.w2 = tile_bf16(head.markov_w2.weight.detach()[head._w2_rows])
        self.local = PeerBuffer(dm.local_bytes(), group, rank, 1, device)
        self.exchange = PeerBuffer(dm.exchange_bytes(), group, rank, dm.TP, device)
        self.local.bytes.zero_()
        self.exchange.bytes.zero_()
        self.epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
        ticks = guard.deadline_ticks(float(deadline_s))
        low = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = low - (1 << 32) if low >= 1 << 31 else low
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        site, after = guard.fault_injection(rank) or (0, 0)
        self.builds = [
            dm.MarkovBuild(rows=rows, steps=gamma, fault_site=site, fault_after=after)
            for rows in range(1, self.max_bs + 1)
        ]
        for key in self.builds:
            compile_only(dm.build(key))
        # no rank launches before every rank's flags and hand-offs are zero
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def supports(self, bs: int) -> bool:
        return 1 <= bs <= self.max_bs

    def walk(self, *, base_logits, anchor, temps, tokens_out, corrected_out) -> torch.Tensor:
        """The block's tokens [bs, steps], in ``tokens_out``; its step logits in
        ``corrected_out``. Advances the noise's block counter, as SGLang's block does."""
        bs, steps, _ = base_logits.shape
        tokens = tokens_out.view(bs, steps)
        self.epoch[0].add_(1)
        dm.markov_launch(
            self.builds[bs - 1], w1=self.w1, w2_tiled=self.w2, base=base_logits,
            logits=corrected_out, anchor=anchor.long(), temps=temps, noise_key=self.noise.key,
            offset=self.noise.offset, out=tokens, vocab_start=self.rank * dm.WIDTH,
            local=self.local.bytes, exchange=self.exchange.addresses, rank=self.rank,
            epoch=self.epoch,
        )  # fmt: skip
        self.noise.offset.add_(1)
        self._report_capture(bs)
        return tokens

    def _report_capture(self, bs: int) -> None:
        if bs not in self.uncaptured or not torch.cuda.is_current_stream_capturing():
            return
        self.uncaptured.remove(bs)
        self.captured.add(bs)
        if not self.uncaptured:
            logger.info(
                "monokernel: every draft graph is captured; the Markov block is one launch at "
                "batch sizes %s",
                sorted(self.captured),
            )


def walker_factory(model, *, rank, group, deadline_s):
    """What SGLang calls with the sampler's setup: a ``MarkovWalk``, or None, logged, where a rank
    cannot run it. Collective."""

    def build(*, gamma, max_bs, noise, greedy_draft, sharded_accept, estimator):
        why = refusal(
            model, rank, gamma=gamma, greedy_draft=greedy_draft, sharded_accept=sharded_accept,
            estimator=estimator,
        )  # fmt: skip
        why = _agreed(why, group)
        if why is not None:
            logger.warning("monokernel: no one-launch Markov block: %s", why)
            return None
        walk = MarkovWalk(
            model.markov_head, gamma=gamma, max_bs=max_bs, noise=noise, rank=rank, group=group,
            deadline_s=deadline_s, capture_sizes=_capture_sizes(),
        )  # fmt: skip
        logger.info(
            "monokernel: the draft's Markov block runs its %d steps in one launch, up to %d "
            "requests (%.0f MiB: the tiled W2 and the hand-off buffers)",
            gamma,
            walk.max_bs,
            (walk.w2.numel() * 2 + dm.local_bytes() + dm.exchange_bytes()) / 2**20,
        )
        return walk

    return build
