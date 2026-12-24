# SPDX-License-Identifier: Apache-2.0
"""The DCP8 launches on eight gfx950 GPUs: the bytes of SGLang's separate launches, eagerly and in a replayed graph.

Every launch finds its output, and the exchange memory it will read, full of a pattern: a store it leaves out shows."""

import socket
import sys

import pytest
import torch
import torch.distributed as dist

WORLD = 8
BF = torch.bfloat16
# launches back to back: consecutive ones alternate the halves of the exchange, and a rank may run one ahead
LAYERS = 8
# both orders of operations (they change at 24 rows), partial tiles, both inboxes and the third row tile past 128
TAIL_ROWS = (1, 8, 17, 24, 25, 66, 96, 97, 128, 129, 144)
# rows, context and the step the scores are rounded to: one chunk a row, several, ties that need the full rows
TOPK_CASES = ((8, 43520, 0.0), (48, 43520, 0.02), (6, 300000, 0.0), (144, 9000, 0.0))
# the front's: a block a chunk, and at 1M eight chunks a row, more than its select has blocks from 24 rows on
FRONT_CASES = ((8, 43520, 0.0), (16, 300000, 0.02), (18, 1048576, 0.02), (24, 1048576, 0.0), (30, 43520, 0.0), (32, 1048576, 0.02))  # fmt: skip
PATTERN = 0xA5

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < WORLD
    or not torch.version.hip
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    reason="needs eight gfx950 GPUs",
)


class _Group:
    """What SGLang's communicator reads of a GroupCoordinator."""

    def __init__(self, rank: int):
        self.world_size, self.rank_in_group = WORLD, rank
        self.cpu_group = dist.group.WORLD

    def destroy(self) -> None:
        pass


class _Spoiled:
    """The library with every output filled with the pattern ahead of its launch."""

    def __init__(self, ops):
        self._ops = ops

    def __getattr__(self, name):
        return getattr(self._ops, name)

    def tail(self, *args):
        _spoil(args[3])
        self._ops.tail(*args)

    def topk(self, *args):
        _spoil(args[8]), _spoil(args[9])
        self._ops.topk(*args)

    def topk_ahead(self, *args):
        _spoil(args[8]), _spoil(args[9])
        self._ops.topk_ahead(*args)

    def front_query(self, *args):
        _spoil(args[2])
        self._ops.front_query(*args)

    def front_select(self, *args):
        _spoil(args[8]), _spoil(args[9]), _spoil(args[19])
        self._ops.front_select(*args)

    def front_select_ahead(self, *args):
        _spoil(args[8]), _spoil(args[9]), _spoil(args[19])
        self._ops.front_select_ahead(*args)


def _spoil(t: torch.Tensor) -> None:
    t.view(torch.uint8).fill_(PATTERN)


def _differing(got, want) -> int:
    return sum(
        int(
            (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum()
        )
        for a, b in zip(got, want, strict=True)
    )


def _as_sets(outs) -> tuple:
    """A launch's outputs with each row's slots in ascending order, and where a slot follows a -1: the select of
    ahead.h gives topk.h's slots in another order."""
    seen = ()
    for t in outs:
        if t.dtype == torch.int32 and t.dim() == 2:
            seen += ((t[:, 1:] >= 0) & (t[:, :-1] < 0),)
            t = t.sort(1).values
        seen += (t,)
    return seen


def _total(n: int) -> int:
    t = torch.tensor([int(n)])
    dist.all_reduce(t)
    return int(t)


def _idle() -> None:
    torch.cuda.synchronize()
    dist.barrier()


def _capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = fn()
    return graph, outs


def _compare(name: str, launch, reference, refill, view=tuple) -> None:
    """``launch(i)`` against ``reference()``: eagerly, then replayed on new inputs. The control is an output that
    nothing wrote: it must differ."""
    refill(0)
    bad = _differing(view(sum((launch(i) for i in range(LAYERS)), ())), view(reference()))
    _idle()
    graph, outs = _capture(lambda: sum((launch(i) for i in range(LAYERS)), ()))
    for seed in (1, 2, 3):
        refill(seed)
        want = view(reference())
        for out in outs:
            _spoil(out)
        assert not _total(_differing(view(outs), want) == 0), f"{name}: the control passed"
        _idle()
        graph.replay()
        torch.cuda.synchronize()
        bad += _differing(view(outs), want)
    bad = _total(bad)
    if dist.get_rank() == 0:
        print(f"CHECK {name}: bytes differing {bad} (4 rounds of {LAYERS} launches, 8 ranks)", flush=True)  # fmt: skip
    assert bad == 0, name


def _check_tail(rank: int, device, comm, rows_list) -> None:
    from sglang.kernels.ops.communication.dcp_a2a_hip import dcp_a2a_lse_reduce_hip
    from sglang.kernels.ops.gemm.dsa_bmm96_hip import (  # fmt: skip
        can_use_bmm96,
        dsa_bmm96_wvc,
        tile_bmm96_weight,
    )

    from sgl_amd_mono.kimi_k31.gfx950.dcp8 import host

    tail = host.Tail(dist.group.WORLD, rank, device, max(rows_list))
    tail.warm_up()
    gen = torch.Generator(device=device).manual_seed(100 + rank)
    weights = [(torch.randn(96, 512, 128, generator=gen, device=device) / 16).to(BF) for _ in range(LAYERS)]  # fmt: skip
    tiled = [tile_bmm96_weight(w) for w in weights]
    for rows in rows_list:
        xs = [
            torch.empty(rows, 96, 512, dtype=BF, device=device) for _ in range(LAYERS)
        ]
        lses = [torch.empty(rows, 96, device=device) for _ in range(LAYERS)]
        # the gate as Kimi-K3's front leaves it: a slice of a wider row
        gates = [torch.empty(rows, 3808, dtype=BF, device=device)[:, 2272:] for _ in range(LAYERS)]  # fmt: skip

        def refill(seed: int) -> None:
            """Ranks without keys (LSE -inf, partial NaN), +inf and NaN LSE, and a row that no rank has."""
            gen = torch.Generator(device=device).manual_seed(
                1000 * rows + 10 * seed + rank
            )
            for i, (x, lse, gate) in enumerate(zip(xs, lses, gates)):
                for t, scale in ((x, 1.0), (lse, 6.0 if i % 2 else 0.5), (gate, 3.0)):
                    t.copy_(torch.randn(t.shape, generator=gen, device=device) * scale)
                gone = torch.rand(lse.shape, generator=gen, device=device) < 0.3
                gone[i % rows] = True
                lse[gone], x[gone] = float("-inf"), float("nan")
                lse[(i + 1) % rows, rank] = float("inf")
                lse[(i + 2) % rows, (rank + 5) % 96] = float("nan")

        for gated in (True, False):

            def launch(i: int):
                return (
                    tail(
                        partials=xs[i], lse=lses[i], w_vc_tiled=tiled[i], base_e=True,
                        gate=gates[i] if gated else None,
                    ),
                )  # fmt: skip

            def reference():
                outs = ()
                for x, lse, w, t, gate in zip(xs, lses, weights, tiled, gates):
                    v = x.new_empty(rows, 96, 128)
                    if can_use_bmm96(x, t, k_dim=512):
                        dsa_bmm96_wvc(x, t, v)
                    else:
                        torch.bmm(x.transpose(0, 1), w, out=v.transpose(0, 1))
                    outs += (
                        dcp_a2a_lse_reduce_hip(
                            v, lse, comm, is_lse_base_on_e=True,
                            output_gate=gate if gated else None,
                        ),
                    )  # fmt: skip
                return outs

            _compare(f"tail rows {rows} gated {gated}", launch, reference, refill)
        # every word a launch reads was sent for it: with all ranks idle, the half it will read is spoiled first
        box = next(b for b in tail.inboxes if rows <= b.rows)
        data_bytes, lse_bytes = 12 * 8 * 8 * box.rows * 32, 12 * 8 * box.rows * 4
        want, got = reference(), ()
        for i in range(LAYERS):
            _idle()
            half = (int(box.epochs[0]) + 1) % 2
            _spoil(box.memory.bytes[half * data_bytes :][:data_bytes])
            _spoil(box.memory.bytes[2 * data_bytes + half * lse_bytes :][:lse_bytes])
            _idle()
            got += launch(i)
        assert not _total(_differing(got, want)), f"tail rows {rows}, spoiled inbox"


def _check_topk(rank: int, device, cases, ahead: bool = False) -> None:
    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (  # fmt: skip
        dcp_global_slots_localized_hip,
        dcp_local_candidates_hip,
    )
    from sglang.srt.layers.dcp.layout import get_dcp_lens

    from sgl_amd_mono.kimi_k31.gfx950.dcp8 import host

    topk = host.TopK(dist.group.WORLD, rank, device, ahead)
    topk.warm_up()
    view = _as_sets if ahead else tuple
    span = 64 * WORLD
    for rows, context, step in cases:
        width = context // WORLD + 1
        logits = [torch.empty(rows, width, device=device) for _ in range(LAYERS)]
        lens = [
            torch.empty(rows, dtype=torch.int32, device=device) for _ in range(LAYERS)
        ]
        local = [torch.empty_like(n) for n in lens]
        want = [None] * LAYERS
        pages = -(-context // span)
        table = torch.randperm(
            rows * pages, generator=torch.Generator().manual_seed(rows)
        )
        table = table.view(rows, pages).to(device, torch.int32)

        def refill(seed: int) -> None:
            """Every rank draws every rank's scores from one seed, so the reference needs no exchange."""
            for i in range(LAYERS):
                gen = torch.Generator(device=device).manual_seed(
                    1000 * rows + 10 * i + seed
                )
                n = torch.randint(
                    context // 3, context + 1, (rows,), generator=gen, device=device
                )
                n[i % rows], n[(i + 1) % rows] = 5 + i, context
                lens[i].copy_(n)
                gathered = []
                for r in range(WORLD):
                    s = torch.randn(rows, width, generator=gen, device=device)
                    s = torch.round(s / step) * step if step else s
                    mine = get_dcp_lens(lens[i], WORLD, r).to(torch.int32)
                    scores, positions = dcp_local_candidates_hip(s, mine, WORLD, r)
                    gathered.append(scores)
                    if r == rank:
                        logits[i].copy_(s), local[i].copy_(mine)
                        own = positions
                slots = torch.empty(rows, host.TOPK, dtype=torch.int32, device=device)
                counts = torch.empty_like(lens[i])
                dcp_global_slots_localized_hip(torch.cat(gathered), own, lens[i], table, slots, counts, span, WORLD, rank)  # fmt: skip
                want[i] = (slots, counts)

        def launch(i: int):
            counts = torch.empty_like(lens[i])
            slots = topk(
                logits=logits[i], local_lens=local[i], global_lens=lens[i], page_table=table,
                topk=host.TOPK, page_size=64, out_len=counts,
            )  # fmt: skip
            return slots, counts

        pulled = int(topk.state[-1])
        name = f"topk{topk.suffix} rows {rows} context {context} step {step}"
        _compare(name, launch, lambda: sum(want, ()), refill, view)
        pulled = int(topk.state[-1]) - pulled
        assert _total(pulled) > 0 or not step, f"{name}: no row needed the full rows"
        got = ()
        for i in range(LAYERS):
            _idle()
            halves = (topk.state[:rows].long() + 1) % 2
            exchange = topk.data.bytes.view(2, host.TOPK_ROWS, -1)
            exchange[halves, torch.arange(rows, device=device)] = PATTERN
            _idle()
            got += launch(i)
        assert not _total(_differing(view(got), view(sum(want, ())))), f"{name}, spoiled exchange"


def _check_front(rank: int, device, cases, ahead: bool = False) -> None:
    """The front against ``topk.hip`` and SGLang's merged GEMM and w_kc, which is ``dsa_bmm96_wkc`` or, past its rows,
    ``torch.bmm``, on the server's order of calls."""
    from sglang.kernels.ops.gemm.dsa_bmm96_hip import (  # fmt: skip
        can_use_bmm96,
        dsa_bmm96_wkc,
        tile_bmm96_weight,
    )
    from sglang.srt.layers.dcp.layout import get_dcp_lens
    from sglang.srt.layers.quantization.unquant_hip import a16w16_linear

    from sgl_amd_mono.kimi_k31.gfx950.dcp8 import host

    topk = host.TopK(dist.group.WORLD, rank, device)
    front = host.Front(host.TopK(dist.group.WORLD, rank, device, ahead))
    view = _as_sets if ahead else tuple
    host.FRONT_ROWS = frozenset(rows for rows, *_ in cases)
    topk.warm_up(), front.topk.warm_up()
    gen = torch.Generator(device=device).manual_seed(
        7
    )  # the ranks hold the same weights
    weights = [(torch.randn(22528, 1536, generator=gen, device=device) / 39).to(BF) for _ in range(2)]  # fmt: skip
    w_kc_plain = (torch.randn(96, 128, 512, generator=gen, device=device) / 11).to(BF)
    w_kc = tile_bmm96_weight(w_kc_plain)
    for rows, context, step in cases:
        width, pages = context // WORLD + 1, -(-context // (64 * WORLD))
        xs = [torch.empty(rows, 1536, dtype=BF, device=device) for _ in range(LAYERS)]
        logits = [torch.empty(rows, width, device=device) for _ in range(LAYERS)]
        lens = [
            torch.empty(rows, dtype=torch.int32, device=device) for _ in range(LAYERS)
        ]
        local = [torch.empty_like(n) for n in lens]
        table = torch.arange(rows * pages, dtype=torch.int32, device=device).view(rows, pages)  # fmt: skip

        def refill(seed: int) -> None:
            for i in range(LAYERS):
                every = torch.Generator(device=device).manual_seed(
                    1000 * rows + 10 * i + seed
                )
                own = torch.Generator(device=device).manual_seed(
                    1000 * rows + 10 * i + seed + 10**6 * (rank + 1)
                )
                xs[i].copy_(torch.randn(rows, 1536, generator=every, device=device))
                n = torch.randint(context // 3, context + 1, (rows,), generator=every, device=device)  # fmt: skip
                n[i % rows], n[(i + 1) % rows] = 5 + i, context
                lens[i].copy_(n), local[i].copy_(get_dcp_lens(lens[i], WORLD, rank))
                s = torch.randn(rows, width, generator=own, device=device)
                logits[i].copy_(torch.round(s / step) * step if step else s)

        def select(run, i: int):
            counts = torch.empty_like(lens[i])
            slots = run(
                logits=logits[i], local_lens=local[i], global_lens=lens[i], page_table=table,
                topk=host.TOPK, page_size=64, out_len=counts,
            )  # fmt: skip
            return slots, counts

        def launch(i: int):
            q = front.query(q=xs[i], weight=weights[i % 2], w_kc_tiled=w_kc)
            return q, *select(front.select, i), front.absorbed()

        def reference():
            outs = ()
            for i, x in enumerate(xs):
                q = a16w16_linear(x, weights[i % 2])
                absorbed = q.new_empty(rows, 96, 512)
                heads = q[:, : 96 * 192].view(rows, 96, 192)[..., :128]
                if can_use_bmm96(heads, w_kc, k_dim=128):
                    dsa_bmm96_wkc(heads, w_kc, absorbed)
                else:
                    torch.bmm(heads.transpose(0, 1), w_kc_plain, out=absorbed.transpose(0, 1))  # fmt: skip
                outs += (q, *select(topk, i), absorbed)
            return outs

        name = f"front{front.topk.suffix} rows {rows} context {context} step {step}"
        _compare(name, launch, reference, refill, view)
        want, got = reference(), ()
        for i in range(LAYERS):
            _idle()
            halves = (front.topk.state[:rows].long() + 1) % 2
            exchange = front.topk.data.bytes.view(2, host.TOPK_ROWS, -1)
            exchange[halves, torch.arange(rows, device=device)] = PATTERN
            _idle()
            got += launch(i)
        assert not _total(_differing(view(got), view(want))), f"{name}, spoiled exchange"


def _run(rank: int, port: int, tail_rows, topk_cases, front_cases, ahead) -> None:
    from sglang.srt.layers.attention.dsa.dcp_a2a_comm_hip import (  # fmt: skip
        destroy_all_dcp_ll_comms_hip,
        init_dcp_ll_comm_hip,
    )

    from sgl_amd_mono.kimi_k31.gfx950 import dcp8

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)  # fmt: skip
    group = _Group(rank)
    try:
        spoiled = _Spoiled(dcp8.ops())
        dcp8.ops = lambda: spoiled
        if tail_rows:
            comm = init_dcp_ll_comm_hip(group, device)
            assert comm is not None and comm.a2a_enabled
            _check_tail(rank, device, comm, tail_rows)
        if topk_cases:
            _check_topk(rank, device, topk_cases, ahead)
        if front_cases:
            _check_front(rank, device, front_cases, ahead)
        _idle()
    finally:
        destroy_all_dcp_ll_comms_hip(group)
        dist.destroy_process_group()


def run(tail_rows=(), topk_cases=(), front_cases=(), ahead=False) -> None:
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(
        _run,
        args=(port, tail_rows, topk_cases, front_cases, ahead),
        nprocs=WORLD,
    )


def test_the_tail_has_the_bytes_of_the_separate_launches():
    run(tail_rows=TAIL_ROWS)


def test_the_topk_has_the_bytes_of_the_separate_launches():
    run(topk_cases=TOPK_CASES)


def test_the_front_has_the_bytes_of_the_separate_launches():
    run(front_cases=FRONT_CASES)


def test_the_select_ahead_of_the_cut_has_the_same_slots_of_every_row():
    run(topk_cases=TOPK_CASES, front_cases=FRONT_CASES, ahead=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-s"]))
