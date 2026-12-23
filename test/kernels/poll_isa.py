# SPDX-License-Identifier: Apache-2.0
"""Offline gfx950 test of every wait on another CTA or GPU: python test/kernels/poll_isa.py OUTDIR [NAME ..].

Two lanes of a wave can load one address in one instruction and get the word from before
and after a store. A wait may therefore let a whole wave go on only for a reason that the
call names (``sync.Agrees``). This builds the launches (no weights, no GPU, a fresh
OUTDIR) and looks for each wait in the final machine code: its ``s_sleep`` carries the
wait's number here, which ties it to its call and changes nothing else.

- no reason, or OWN_ADDRESS: every way into the retry is a branch on EXEC behind an update
  that keeps the lanes still waiting.
- ONE_LANE: that, or EXEC holds one lane: the mask compares the thread's number.

A new lowering fails here: a reason to read the listing, not to relax the test.
"""

import argparse
import inspect
import os
import re
import sys
from collections import Counter, defaultdict
from importlib.util import find_spec
from pathlib import Path

FIRST = 1000  # the number of the first wait's sleep; other sleeps keep their own
NARROW = ("s_and_saveexec_b64", "s_and_b64 exec,", "s_andn2_b64 exec,")
REG = re.compile(r"\b([vsa])\[(\d+):(\d+)\]|\b([vsa])(\d+)\b|\b(vcc|exec)\b")


def regs(text):
    out = set()
    for m in REG.finditer(text):
        if m[1]:
            out |= {f"{m[1]}{i}" for i in range(int(m[2]), int(m[3]) + 1)}
        else:
            out.add(m[4] + m[5] if m[4] else m[6])
    return out


class Listing:
    """A kernel's final assembly as a graph of instructions."""

    def __init__(self, text):
        labels, self.code, self.line = {}, [], []
        for n, raw in enumerate(text.splitlines(), 1):
            s = " ".join(raw.partition(";")[0].split())
            if s.endswith(":"):
                labels[s[:-1]] = len(self.code)
            elif re.match(r"^[a-z]\w+", s):
                self.line.append(n)
                self.code.append(s)
        self.pred, self.succ = defaultdict(set), defaultdict(set)
        for i, s in enumerate(self.code):
            to = (
                {labels[s.split()[1]]}
                if s.startswith(("s_branch ", "s_cbranch_"))
                else set()
            )
            if not s.startswith(("s_branch ", "s_endpgm", "s_setpc")):
                to.add(i + 1)
            for j in to:
                self.succ[i].add(j)
                self.pred[j].add(i)

    def written(self, i):
        op, _, args = self.code[i].partition(" ")
        if op.startswith(
            ("s_cbranch", "s_branch", "buffer_store", "ds_write", "s_wait", "s_nop")
        ):
            return set()
        out = regs(args.split(",")[0])
        return out | {"exec"} if "saveexec" in op else out

    def read(self, i):
        op, _, args = self.code[i].partition(" ")
        if op.startswith(
            ("buffer_store", "ds_write", "global_store", "flat_store", "scratch_store")
        ):
            return regs(args)
        return regs(args.partition(",")[2]) | (
            {"vcc"} if op.startswith("v_cndmask") else set()
        )

    def decisions(self, i):
        """The conditional branches that lead to ``i``. All paths back: a peeled first
        test can stand hundreds of instructions away, behind an s_branch."""
        seen, todo = set(), [i]
        while todo:
            j = todo.pop()
            if j in seen:
                continue
            seen.add(j)
            if self.code[j].startswith("s_cbranch_"):
                yield j
            else:
                todo.extend(self.pred[j])

    def defs(self, i, reg):
        """Where the value of ``reg`` at ``i`` was written; -1: at the kernel's start.
        ``reg`` "v104, 8": a scalar's place in a lane of a VGPR."""
        seen, todo, out = set(), [i], set()
        while todo:
            j = todo.pop()
            for k in self.pred[j] or {-1}:
                if k in seen:
                    continue
                seen.add(k)
                v, _, lane = reg.partition(", ")
                if lane:
                    m = (
                        re.match(r"v_writelane_b32 (v\d+), \S+, (\d+)$", self.code[k])
                        if k >= 0
                        else None
                    )
                    hit = m and m.groups() == (v, lane)
                else:
                    hit = k >= 0 and reg in self.written(k)
                if k < 0 or hit:
                    out.add(k)
                else:
                    todo.append(k)
        return out

    def each_lane(self, j):
        """Branch ``j`` is on EXEC, behind an update that keeps the lanes still waiting."""
        if not self.code[j].startswith("s_cbranch_exec"):
            return False
        for k in range(j - 1, max(j - 16, -1), -1):
            if "exec" in self.written(k):
                return self.code[k].startswith(NARROW)
        return False

    def thread_number(self, i, reg, depth=0):
        """``reg`` at ``i`` differs in every lane: the thread's id (v0), or bits of it that
        hold the lane's six."""
        if depth > 8:
            return False
        for d in self.defs(i, reg):
            if d < 0:
                if reg != "v0":
                    return False
                continue
            s = self.code[d]
            m = re.match(r"v_(?:and_b32_e(?:32|64)|bfe_u32) \w+, (.*)$", s)
            if m:
                args = [a.strip() for a in m[1].split(",")]
                wide = [a for a in args if re.fullmatch(r"0x[0-9a-f]+|\d+", a)]
                if s.startswith("v_bfe") and args[1:] and int(args[1], 0) == 0:
                    good = int(args[2], 0) >= 6
                else:
                    good = any(int(a, 0) & 63 == 63 for a in wide)
                source = [a for a in args if re.fullmatch(r"v\d+", a)]
            elif re.match(r"v_mov_b32(_e32|_e64)? |v_accvgpr_", s):
                good, source = True, re.findall(r"\b[va]\d+\b", s.partition(",")[2])
            else:
                return False
            if (
                not good
                or len(source) != 1
                or not self.thread_number(d, source[0], depth + 1)
            ):
                return False
        return True

    def one_lane(self, i):
        """Every way to ``i`` last narrowed EXEC by a compare of the thread's number with
        one constant."""
        seen, todo = set(), [i]
        while todo:
            j = todo.pop()
            for k in self.pred[j]:
                if k in seen:
                    continue
                seen.add(k)
                if "exec" not in self.written(k) or self.code[k].startswith(
                    "s_or_b64 exec, exec"
                ):
                    todo.append(k)
                    continue
                masks, ok, known = (
                    [(k, r) for r in self.read(k) - {"exec"}],
                    False,
                    set(),
                )
                while masks and not ok:
                    at, r = masks.pop()
                    if (at, r) in known:
                        continue
                    known.add((at, r))
                    for d in self.defs(at, r):
                        if d < 0:
                            continue
                        m = re.match(
                            r"v_cmp_eq_[ui]32_e\d+ [^,]+, (\d+|0x[0-9a-f]+), (v\d+)$",
                            self.code[d],
                        )
                        if m and self.thread_number(d, m[2]):
                            ok = True
                        elif self.code[d].startswith(("s_and_b64", "s_mov_b64")):
                            masks += [(d, q) for q in self.read(d) - {"exec"}]
                        elif self.code[d].startswith("v_readlane_b32"):
                            masks.append((d, self.code[d].split(", ", 1)[1]))
                        elif self.code[d].startswith("v_writelane_b32"):
                            masks.append((d, self.code[d].split(", ")[1]))
                if not ok:
                    return False
        return bool(seen)

    def how(self, i):
        """How the lanes leave the wait whose sleep is ``i``."""
        branches = set(self.decisions(i))
        if not branches:
            return "NO TEST"
        if all(self.each_lane(j) for j in branches):
            return "each lane"
        wave = [j for j in branches if not self.each_lane(j)]
        if all(self.one_lane(j) for j in wave):
            return "one lane"
        return f"THE WAVE, line {self.line[wave[0]]}: {self.code[wave[0]]}"


def check(text, waits):
    """``waits``: the traced waits' (call, reason or None), by number -> their (call, reason,
    how the lanes leave) as found in the code, and what is wrong with it."""
    a, found, bad = Listing(text), {}, []
    good = {
        None: {"each lane"},
        "OWN_ADDRESS": {"each lane"},
        "ONE_LANE": {"each lane", "one lane"},
    }
    for i, s in enumerate(a.code):
        if s.startswith("s_sleep ") and int(s.split()[1], 0) >= FIRST:
            n = int(s.split()[1], 0) - FIRST
            call, reason = waits[n]
            how = a.how(i)
            found.setdefault(n, set()).add(how)
            if how not in good[reason]:
                bad.append(
                    f"line {a.line[i]}, {call}, {reason or 'no reason named'}: {how}"
                )
    bad += [
        f"{waits[n][0]}: traced, but not in the code"
        for n in range(len(waits))
        if n not in found
    ]
    return [(*waits[n], how) for n in sorted(found) for how in sorted(found[n])], bad


def number_waits():
    """Every wait that is traced from here on -> the list its number indexes."""
    from flydsl.expr import rocdl

    from sgl_amd_mono.common import sync

    waits, sleep, own = [], rocdl.s_sleep, []

    def numbered(func):
        def call(*args, **kwargs):
            f = sys._getframe(1)
            if own:  # the masked wait falls back to the other: one wait
                n = own[-1]
            else:
                reason = f.f_locals["wave_agrees"]
                while f.f_back and (
                    Path(f.f_code.co_filename).name in ("sync.py", "ops.py")
                    or "flydsl" in f.f_code.co_filename
                ):
                    f = f.f_back
                waits.append(
                    (
                        f"{Path(f.f_code.co_filename).stem}.{f.f_code.co_name}:{f.f_lineno}",
                        reason and reason.name,
                    )
                )
                n = FIRST + len(waits) - 1
            own.append(n)
            rocdl.s_sleep = lambda _: sleep(n)
            try:
                return func(*args, **kwargs)
            finally:
                rocdl.s_sleep = sleep
                own.pop()

        return call

    sync._wait, sync._wait_masked = numbered(sync._wait), numbered(sync._wait_masked)
    return waits


def probes():
    """The waits of other models and the helpers that no Kimi launch calls."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr.typing import Int64

    from sgl_amd_mono.common import epoch, guard, sync
    from sgl_amd_mono.common.ops import CM_DEV, CM_SYS, ld_i32, rsrc
    from sgl_amd_mono.deepseek_v4.gfx950.kernels import helpers
    from sgl_amd_mono.deepseek_v41.gfx950.attention import device as v41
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

        # without a guard Qwen's own wait is another one; its fallback calls _spin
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

    @flyc.jit
    def launch(box: Int64, out: Int64, e: Int64, stream: fx.Stream):
        kernel(box, out, e).launch(grid=(1,), block=(512,), stream=stream)

    return launch


def builds():
    """{name: how to build the launch}: a build of each kind that is launched."""
    from sgl_amd_mono.kimi_k3.gfx950 import kda_layer
    from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
    from sgl_amd_mono.kimi_k3.gfx950.attention import (
        dsa_core,
        index_plan,
        index_split,
        kda,
        mla_pre,
        sparse_core,
    )
    from sgl_amd_mono.kimi_k31.gfx950 import draft_markov, draft_post_mlp, layer
    from sgl_amd_mono.kimi_k31.gfx950 import dsa_post as dp
    from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
    from sgl_amd_mono.kimi_k31.wide import cfg_rows
    from sgl_amd_mono.muse_spark import tpx_fp8x

    routed = k2.K2_OPT | k2.OPT_ROUTE8 | k2.OPT_TABLE_FIRST
    k1 = kda.KdaPreBuild(8, 8, 1, False, 11, ring=True, wfmt=kda.W_BF16_TILED)
    cfg = layer.LayerCfg(*(Gemm(*map(int, c.split(":"))) for c in cfg_rows(16, 8, 0)))
    out = {
        "helpers": probes,
        "joined": lambda: dsa_core.build(dsa_core.DsaCoreBuild(pages=33)),
        "split": lambda: index_split.build(index_plan.IndexSplitBuild(pages=33)),
        "sparse": lambda: sparse_core.build(sparse_core.SparseCoreBuild()),
        "k2": lambda: k2.build(k2.K2Build(8, 8, guint=True, opt=k2.K2_OPT)),
        "k2-routed": lambda: k2.build(k2.K2Build(8, 8, guint=True, opt=routed)),
        "kda": lambda: kda.build(k1),
        "merged": lambda: kda_layer.build(
            kda_layer.KdaLayerBuild(
                k1, k2.K2Build(8, 1, guint=True, opt=routed), x_direct=True
            )
        ),
        "mla": lambda: mla_pre.build(mla_pre.MlaPreBuild(tokens=8, nblocks=1)),
        "markov": lambda: draft_markov.build(draft_markov.MarkovBuild(rows=1)),
        "draft": lambda: draft_post_mlp.build_draft_post_mlp(7)[0],
        "wide-kda": lambda: layer.kda_layer(16, cfg, 8, layer.mf.NF, sort=True)[0],
        "wide-dsa": lambda: dp.dsa_post(
            16, cfg.oproj, cfg.front, cfg.sdown, layer.mf.NF, 1, sort=True
        )[0],
        "muse": lambda: tpx_fp8x.build_fused(8, 8, 4096, 512, 512, 8)[0],
    }
    if find_spec("sgl_amd_mono.kimi_k31.gfx950.dsa16"):
        from sgl_amd_mono.kimi_k31.gfx950.dsa16 import index_plan as pair
        from sgl_amd_mono.kimi_k31.gfx950.dsa16 import selector

        out["index16"] = lambda: selector.build(pair.pair_plan(16, pair.PAIR_WIDTH))
    if find_spec("sgl_amd_mono.kimi_k3.gfx950.attention.sparse_partial"):
        from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_partial as sp

        for rows in (8, 16, 24, 32):  # a CTA's head tiles differ; 32 takes two rounds
            out[f"dcp8-sparse-{rows}"] = lambda rows=rows: sp.build(
                sp.SparsePartialBuild(rows=rows)
            )
    if find_spec("sgl_amd_mono.kimi_k3.gfx950.stages.quarter_seam"):
        from sgl_amd_mono.kimi_k3.gfx950 import kda_run

        seam = routed | k2.OPT_QUARTERS
        k = k2.K2Build(8, 1, guint=True, opt=seam)
        out["k2-seam"] = lambda: k2.build(k2.K2Build(8, 8, guint=True, opt=seam))
        out["merged-seam"] = lambda: kda_layer.build(
            kda_layer.KdaLayerBuild(k1, k, x_direct=True, mlp_seam_only=True)
        )
        out["four"] = lambda: kda_run.build(
            kda_run.KdaRunBuild(
                k1, k, layers=4, loads_done=True, head=True, x_direct=True
            )
        )
    return out


def main(out, names):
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
    waits, wrong = number_waits(), 0
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _compile_only

    every, seen = builds(), set()
    for name in names or every:
        del waits[:]
        launch = every[name]()
        _compile_only(
            launch,
            *([0] * (len(inspect.signature(launch.func).parameters) - 1)),
            fx.Stream(None),
        )
        (path,) = set(out.glob("*/*final_isa.s")) - seen
        seen.add(path)
        found, bad = check(path.read_text(), waits)
        print(
            f"WAITS {name}: {len(waits)};",
            ", ".join(
                f"{n} {r or 'no reason named'} -> {h}"
                for (r, h), n in sorted(
                    Counter((r, h) for _, r, h in found).items(), key=str
                )
            ),
            "" if not bad else f"| WRONG {bad}",
            flush=True,
        )
        wrong += len(bad)
    print("PASS" if not wrong else f"FAIL: {wrong}")
    return int(bool(wrong))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    sys.exit(main(args.out.resolve(), args.names))
