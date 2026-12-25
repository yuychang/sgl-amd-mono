# SPDX-License-Identifier: Apache-2.0
"""The host side of a DSA layer's K2 and the three KDA layers behind it in one launch (the kernel: ``kda_run``,
``head``): which layers it takes, its operand table, and the launch of a served step.

The table holds the weights' and the state pools' addresses. A CUDA graph keeps the table's own address, so a table
is filled before the capture (SGLang runs a graph's forward eagerly first) and never changed or freed after it. A step
whose table is not there yet inside a capture keeps the separate launches."""

import dataclasses
from typing import Any, Optional

import msgspec
import torch

from sgl_amd_mono.kimi_k3.gfx950 import k1, kda_layer_host, kda_run
from sgl_amd_mono.kimi_k3.gfx950 import layer as k2

LAYERS = 4


class Run(msgspec.Struct):
    layers: list  # the packed layers, the DSA layer first
    key: kda_run.KdaRunBuild
    tables: dict = msgspec.field(default_factory=dict)  # {its rows: the device tensor}


def key_of(layers: list) -> Optional[kda_run.KdaRunBuild]:
    """The one build of a DSA layer and the KDA layers behind it, or None where their own builds are not the ones it joins."""
    dsa, first, *rest = layers
    if dsa.k1 is not None or any(p.k1 is None or p.fused is None or not p.fused.x_direct for p in (first, *rest)):
        return None
    last, writes = rest[-1].fused, first.key.reset
    before = last.k2.nblocks - int(writes)
    want = [
        dsa.key == msgspec.structs.replace(last.k2, nblocks=before),
        msgspec.structs.replace(first.key, reset=False, opt=last.k2.opt) == last.k2,
        first.key.opt & ~k2.OPT_SEAMS == last.k2.opt & ~k2.OPT_SEAMS and first.fused.mlp_seam_only == (not writes),
        first.k1.key == dataclasses.replace(last.k1, nblocks=before, write_idx=before if writes else -1),
        all(p.fused == last for p in rest),
    ]
    key = kda_run.KdaRunBuild(
        k1=last.k1, k2=last.k2, layers=LAYERS, loads_done=True, head=True, writes=writes, x_direct=True
    )  # fmt: skip
    return key if all(want) and kda_run.supported(key) else None


def runs_of(packed: dict) -> dict:
    """{a DSA layer: its run}, at one launch width."""
    runs = {}
    for i in packed:
        layers = [packed.get(i + j) for j in range(LAYERS)]
        key = None if None in layers else key_of(layers)
        if key is not None:
            runs[i] = Run(layers=layers, key=key)
    return runs


def leaves(run: Run, captured) -> bool:
    """Whether the run leaves every output that is kept (``captured``: layer ids): it has only its first and last layer's."""
    return not set(captured or ()) & {p.i for p in run.layers[1:-1]}


def _prefixes(runner) -> list:
    """The runner's prefix buffer and a second one: a run's updated prefixes alternate."""
    if getattr(runner, "prefix_pair", None) is None:
        runner.prefix_pair = [runner.prefix, torch.empty_like(runner.prefix)]
    return runner.prefix_pair


def _table(runner, run: Run, states: list, blocks) -> Optional[torch.Tensor]:
    operands = [
        (None if p.k1 is None else {**k1._weight_args(p.k1), **st}, kda_layer_host.k2_weights(runner, p))
        for p, st in zip(run.layers, states)
    ]
    rows = kda_run.table_rows(run.key, operands, prefixes=_prefixes(runner), blocks=blocks)
    at = tuple(map(tuple, rows))
    if at not in run.tables:
        if torch.cuda.is_current_stream_capturing():
            return None
        run.tables[at] = torch.tensor(rows, dtype=torch.int64, device=blocks.device)
    return run.tables[at]


def _launch(runner, run: Run, states: list, **given) -> bool:
    table = _table(runner, run, states, given["blocks"])
    if table is not None:
        kda_run.kda_run_launch(run.key, table, layer=run.layers[0].i, given=given, **runner.launch_args(run.key.k2))
    return table is not None


def warmup(runner, run: Run, core, stream, blocks, out) -> None:
    """One launch on the layers' weights and throwaway activations and state: it compiles the kernel."""
    states = [None] + [kda_layer_host.blank_state(runner, p) for p in run.layers[1:]]
    kept = torch.empty_like(out)
    assert _launch(
        runner, run, states, stream=stream, core=core, kept=kept, out=out, blocks=blocks, st_idx=states[1]["st_idx"]
    )  # fmt: skip


def launch(runner, run: Run, stream, core, attn_res, state) -> Optional[tuple[Any, Any]]:
    """The four layers -> (the DSA layer's output, the last layer's), or None where this step keeps the separate launches.
    ``state``: ``k1.prepare``'s, on a step that ``k1.covered`` took for the run's first KDA layer."""
    kept, out = torch.empty_like(stream), torch.empty_like(stream)
    states = [None] + [kda_layer_host.layer_state(p, state) for p in run.layers[1:]]
    done = _launch(
        runner, run, states, stream=stream, core=core, kept=kept, out=out, blocks=attn_res.block_residual,
        st_idx=state["st_idx_i32"],
    )  # fmt: skip
    return (kept, out) if done else None
