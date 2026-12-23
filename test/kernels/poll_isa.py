# SPDX-License-Identifier: Apache-2.0
"""Offline gfx950 regression test: python test/kernels/poll_isa.py OUTDIR.

Use a fresh directory. No weights, GPU or live server needed. Build the real
launches where available and small kernels calling the other poll helpers.
``--check`` instead accepts one or more previously dumped final ISA files.

Require the *positive* shape of a lane-selective poll, including its first
test. A new lowering is a reason to inspect the listing, not a silent pass.
"""

import argparse
import inspect
import os
import re
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path


def check(path):
    labels, code, lines = {}, [], []
    for n, raw in enumerate(path.read_text().splitlines(), 1):
        s = " ".join(raw.partition(";")[0].split())
        if s.endswith(":"):
            labels[s[:-1]] = len(code)
        elif re.match(r"^[a-z]\w+", s):
            lines.append(n)
            code.append(s)
    pred = defaultdict(set)
    for i, s in enumerate(code):
        if s.startswith(("s_branch ", "s_cbranch_")):
            pred[labels[s.split()[1]]].add(i)
        if not s.startswith(("s_branch ", "s_endpgm", "s_setpc")):
            pred[i + 1].add(i)

    def decisions(start):
        # Trace *all* incoming paths. A peeled first test can be hundreds of
        # instructions away from the retry, on the other side of an s_branch.
        seen, todo = set(), [start]
        while todo:
            j = todo.pop()
            if j in seen:
                continue
            seen.add(j)
            if code[j].startswith("s_cbranch_"):
                yield j
            else:
                todo.extend(pred[j])

    sleeps = [i for i, s in enumerate(code) if s.startswith("s_sleep ")]
    assert sleeps, f"{path}: no waits"
    for i in sleeps:
        branches = set(decisions(i))
        assert branches, (path, lines[i], "no incoming poll test")
        for j in branches:
            assert code[j].startswith("s_cbranch_exec"), (
                path,
                lines[i],
                "wave branch into poll",
                lines[j],
                code[j],
            )
            mask = next(
                (
                    k
                    for k in range(j - 1, max(j - 16, -1), -1)
                    if "saveexec" in code[k] or re.match(r"s_\w+ exec,", code[k])
                ),
                None,
            )
            assert mask is not None and code[mask].startswith(
                ("s_and_saveexec_", "s_and_b64 exec,", "s_andn2_b64 exec,")
            ), (path, lines[j], "missing selective EXEC update")
    print(f"{path.parent.name}: {len(sleeps)} waits checked")
    return len(sleeps)


def probes():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr.typing import Int64

    from sgl_amd_mono.common import epoch, guard, sync
    from sgl_amd_mono.common.ops import CM_DEV, CM_SYS, ld_i32, rsrc
    from sgl_amd_mono.deepseek_v4.gfx950.kernels import helpers
    from sgl_amd_mono.deepseek_v41.gfx950.attention import device as v41
    from sgl_amd_mono.kimi_k31.gfx950.stages import gemm_coll
    from sgl_amd_mono.minimax_m31 import sync as minimax
    from sgl_amd_mono.qwen4_35b_a3b.gfx950 import device as q4
    from sgl_amd_mono.qwen38_flash_next.gfx950 import device as q38

    @flyc.kernel(name="mono_poll_users", known_block_size=[512, 1, 1])
    def kernel(box: Int64, out: Int64, e: Int64):
        lane = fx.thread_idx.x
        tag = fx.Int32(7)

        def consume(i, value):
            bo.buffer_store(value, rsrc(out), i * 512 + lane, cache_modifier=CM_DEV)

        def load():
            return ld_i32(box, 0, CM_SYS)

        def pending(v):
            return v < tag

        # No guard: Qwen's normal wait is independent; only its fallback
        # calls _spin. The masked wait also has a separate fallback here.
        consume(0, q4.spin(load, pending))
        consume(1, q38.spin(load, pending))
        consume(2, sync._spin_masked(lambda prev: load(), pending, 1))
        with guard.scope(guard.Guard(e, stop=True)):
            mb = sync.Mailbox(tag)
            a = sync.sreg(box, 0, "box")
            specs = [(a, 0, 1)]
            consume(3, epoch.spin_until(load, pending))
            consume(4, mb.poll(specs)[0][0])
            consume(5, mb.poll_wait(specs, mb.poll_issue(specs))[0][0])
            consume(6, mb.poll_masked(specs)[0][0])
            consume(7, sync.poll_sent(a, [lane])[0])
            consume(8, minimax.Mailbox(tag).poll(specs)[0][0])
            consume(9, v41.Mailbox(tag).poll([(box, 0, 1)])[0][0])
            consume(10, helpers.poll(mb, [(box, 0, 1)], "system")[0][0])
            consume(11, helpers.poll(mb, [(box, 0, 1)])[0][0])
            gemm_coll._arrive_all(lane, box, 0, 2, 0)

    @flyc.jit
    def launch(box: Int64, out: Int64, e: Int64, stream: fx.Stream):
        kernel(box, out, e).launch(grid=(1,), block=(512,), stream=stream)

    return launch


def builds():
    from sgl_amd_mono.kimi_k3.gfx950.attention import dsa_core as dc
    from sgl_amd_mono.kimi_k31.gfx950 import draft_markov, layer
    from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
    from sgl_amd_mono.kimi_k31.wide import cfg_rows
    from sgl_amd_mono.muse_spark import tpx_fp8x

    yield probes(), 13
    yield dc.build(dc.DsaCoreBuild(pages=33)), 8
    yield draft_markov.build(draft_markov.MarkovBuild(rows=1)), 2
    yield tpx_fp8x.build_fused(8, 8, 4096, 512, 512, 8)[0], 3
    cfg = layer.LayerCfg(*(Gemm(*map(int, c.split(":"))) for c in cfg_rows(16, 8, 0)))
    yield layer.kda_layer(16, cfg, 8, layer.mf.NF, sort=True)[0], 25
    # The paired selector and the quarter seam live on independent stacks.
    if find_spec("sgl_amd_mono.kimi_k31.gfx950.dsa16"):
        from sgl_amd_mono.kimi_k31.gfx950.dsa16 import index_plan, selector

        yield selector.build(index_plan.pair_plan(16, index_plan.PAIR_WIDTH)), 5
    if find_spec("sgl_amd_mono.kimi_k3.gfx950.stages.quarter_seam"):
        from sgl_amd_mono.kimi_k3.gfx950 import kda_layer, kda_run
        from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
        from sgl_amd_mono.kimi_k3.gfx950.attention import kda

        opt = k2.K2_OPT | k2.OPT_ROUTE8 | k2.OPT_TABLE_FIRST | k2.OPT_QUARTERS
        k1 = kda.KdaPreBuild(8, 8, 1, False, 11, ring=True, wfmt=kda.W_BF16_TILED)
        k = k2.K2Build(8, 1, guint=True, opt=opt)
        yield k2.build(k2.K2Build(8, 8, guint=True, opt=opt)), 18
        yield (
            kda_layer.build(
                kda_layer.KdaLayerBuild(k1, k, x_direct=True, mlp_seam_only=True)
            ),
            27,
        )
        yield (
            kda_run.build(
                kda_run.KdaRunBuild(
                    k1, k, layers=4, loads_done=True, head=True, x_direct=True
                )
            ),
            28,
        )


def compile_all(out):
    out.mkdir(exist_ok=False)
    os.environ.update(
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_GPU_ARCH="gfx950",
        SGLANG_AMD_MONO_ARCH="gfx950",
        GPU_ARCHS="gfx950",
        FLYDSL_RUNTIME_CACHE_DIR=str(out / "cache"),
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(out),
        COMPILE_ONLY="1",
    )
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _compile_only

    paths = set()
    for launch, expected in builds():
        args = [0 for p in inspect.signature(launch.func).parameters if p != "stream"]
        _compile_only(launch, *args, fx.Stream(None))
        new = set(out.glob("*/*final_isa.s")) - paths
        assert len(new) == 1, (launch, new)
        assert check(next(iter(new))) == expected, (launch, expected)
        paths.update(new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    if args.check:
        for file in args.paths:
            check(file)
    else:
        compile_all(args.paths[0].resolve())
