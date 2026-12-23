# SPDX-License-Identifier: Apache-2.0
"""The resident KDA run's host side: its operand table and what it refuses."""

import dataclasses
import sys
from types import SimpleNamespace

import msgspec
import pytest
import torch

from sgl_amd_mono.kimi_k3.gfx950 import kda_layer as one
from sgl_amd_mono.kimi_k3.gfx950 import kda_run as kr
from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
from sgl_amd_mono.kimi_k3.gfx950.attention import kda
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HD, HIDDEN, NH, PROJ

BF = torch.bfloat16


def key(layers=2, write=False, **kw):
    a = kda.KdaPreBuild(
        tokens=8, qlen=8, nblocks=3, delta=False, state_len=11, ring=True, wfmt=kda.W_BF16_TILED,
        write_idx=3 if write else -1,
    )  # fmt: skip
    b = k2.K2Build(tokens=8, nblocks=3 + write, reset=write, guint=True, opt=k2.K2_OPT)
    return kr.KdaRunBuild(k1=a, k2=b, layers=layers, **kw)


def fake_layer():
    """Operands of the right shapes; the weights' contents are never read here."""
    k1 = {n: torch.zeros(4) for n in ("ares_nw", "ares_qk", "in_nw", "w_fb", "conv_w", "a_log", "dt_bias", "on_w")}
    k1 |= dict(
        w_in=torch.zeros(kda.NPROJ, HIDDEN, dtype=BF), w_in_scale=None, w_in_fab=None,
        conv_state=torch.zeros(1, 3 * PROJ, 11, dtype=BF), rstate=torch.zeros(1, NH, HD, HD),
        st_idx=torch.zeros(1, 8, dtype=torch.int32), num_acc=torch.ones(1, dtype=torch.int32),
        ring=tuple(torch.zeros(1, NH, 16, *t, dtype=d) for t, d in (((HD,), BF), ((HD,), BF), ((HD,), torch.float32), ((), torch.float32))),
    )  # fmt: skip
    b = {n: torch.zeros(4) for n in kr.K2_PTRS if n not in ("prefix_in", "prefix", "out", "w_o")}
    return k1, b | {"w_o": torch.zeros(HIDDEN, PROJ, dtype=BF)}


def test_fields_have_one_place_each():
    assert len(set(kr.FIELDS)) == len(kr.FIELDS) and kr.ROW == 8 * len(kr.FIELDS)


@pytest.mark.parametrize("n", [2, 3])
def test_table_chains_the_stream(n):
    layers = [fake_layer() for _ in range(n)]
    stream, out = torch.zeros(8, HIDDEN, dtype=BF), torch.zeros(8, HIDDEN, dtype=BF)
    pair = [torch.zeros(8, HIDDEN, dtype=BF) for _ in range(2)]
    blocks = torch.zeros(8, 8, HIDDEN, dtype=BF)
    t = kr.run_table(key(n), layers, stream=stream, prefixes=pair, blocks=blocks, out=out)
    at = lambda i, name: int(t[i, kr.FIELDS.index(name)])  # noqa: E731
    for i in range(n):
        # K1 and K2 of a layer read one stream; a later layer's is completed where the last one left its prefix
        came = stream if i == 0 else pair[(i - 1) % 2]
        assert at(i, "k_prefix") == at(i, "prefix_in") == came.data_ptr()
        assert at(i, "prefix") == pair[i % 2].data_ptr() != at(i, "prefix_in")
        assert at(i, "w_in") == layers[i][0]["w_in"].data_ptr() and at(i, "w_o") == layers[i][1]["w_o"].data_ptr()
        assert at(i, "ring_g") == layers[i][0]["ring"][2].data_ptr() and at(i, "w_ins") == 0
        assert (at(i, "blk_sm"), at(i, "blk_sr")) == (blocks.stride(0), blocks.stride(1))


def test_refuses_what_it_cannot_run():
    assert kr.supported(key()) and kr.supported(key(3, hold=True))
    assert not kr.supported(key(1)) and not kr.supported(key(write=True)) and not kr.supported(key(seam="rows"))
    no_reduce = msgspec.structs.replace(key(), k2=msgspec.structs.replace(key().k2, reduce=False))
    assert not kr.supported(no_reduce)


def test_a_seam_names_its_duties():
    for seam in kr.SEAMS.values():
        assert 0 < seam.flags <= seam.ctas and all(callable(getattr(seam, f)) for f in ("attention", "attention_deferred", "mlp"))
    assert kr.SEAMS["columns"] is k2.seam_of(k2.K2_OPT) and kr.SEAMS["quarters"] is k2.seam_of(k2.K2_OPT | k2.OPT_QUARTERS)


@pytest.mark.parametrize("seam", kr.SEAMS.values())
def test_early_in_proj_covers_every_row_group_off_the_seam(seam):
    held = [2 * (b - seam.ctas) + j for b in range(seam.ctas, kr.BLOCKS) for j in range(2) if 2 * (b - seam.ctas) < kda.GEMV_TASKS]
    assert sorted(g for g in held if g < kda.GEMV_TASKS) == list(range(kda.GEMV_TASKS))
    assert kr.supported(key(ahead=6)) and not kr.supported(key(ahead=kda.PER_WAVE + 1))


# ---------------------------------------------------------------- a run that starts with a DSA layer's K2
def headed(writes=False, **kw):
    k = key(4)
    k2_key = msgspec.structs.replace(k.k2, opt=k.k2.opt | k2.OPT_QUARTERS)
    return msgspec.structs.replace(k, **(dict(k2=k2_key, head=True, writes=writes, x_direct=True, loads_done=True) | kw))


def test_headed_runs_keep_the_seams_c1_ships():
    assert kr.supported(headed()) and kr.supported(headed(writes=True))
    assert not kr.supported(headed(k2=key(4).k2))  # K2's seam has four CTAs a row
    assert not kr.supported(headed(seam="quarters")) and not kr.supported(headed(ahead=6)) and not kr.supported(headed(hold=True))
    assert not kr.supported(msgspec.structs.replace(key(4), writes=True))  # a bank write only behind a DSA layer
    shallow = kda.KdaPreBuild(tokens=8, qlen=8, nblocks=1, delta=False, state_len=11, ring=True, wfmt=kda.W_BF16_TILED)
    assert not kr.supported(headed(writes=True, k1=shallow, k2=msgspec.structs.replace(headed().k2, nblocks=1)))


def test_headed_table_holds_nothing_of_a_step():
    layers = [(None, fake_layer()[1]), *(fake_layer() for _ in range(3))]
    pair = [torch.zeros(8, HIDDEN, dtype=BF) for _ in range(2)]
    blocks = torch.zeros(8, 8, HIDDEN, dtype=BF)
    rows = kr.table_rows(headed(), layers, prefixes=pair, blocks=blocks)
    at = lambda i, name: rows[i][kr.FIELDS.index(name)]  # noqa: E731
    assert all(at(i, "blocks") == at(i, "out") == at(i, "st_idx") == 0 for i in range(4))
    assert at(0, "k_prefix") == at(0, "prefix_in") == at(0, "w_in") == at(0, "ring_k") == 0
    for i in range(4):
        assert at(i, "prefix") == pair[i % 2].data_ptr() and at(i, "w_o") == layers[i][1]["w_o"].data_ptr()
        assert (at(i, "blk_sm"), at(i, "blk_sr")) == (blocks.stride(0), blocks.stride(1))
    for i in range(1, 4):
        assert at(i, "k_prefix") == pair[(i - 1) % 2].data_ptr() and at(i, "st_stride") == 8
        assert at(i, "num_acc") == layers[i][0]["num_acc"].data_ptr()


def test_the_kernel_takes_its_arguments_in_the_readers_order():
    from sgl_amd_mono.common.ops import KernArgs

    offs = KernArgs([(n, 8) for n in ("epoch", "scratch", "peers", "table", "tl", *kr.GIVEN)] + [("rank", 4), ("layer", 4)]).offs
    source = __import__("inspect").getsource(kr.build)
    names = source[source.index("def kda_run(") :].split(")", 1)[0].replace("\n", " ").split("(", 1)[1]
    assert [a.split(":")[0].strip() for a in names.split(",") if ":" in a] == list(offs)


# ---------------------------------------------------------------- serving it (kda_run_host, spec)
BLOCK, DSA = 12, {*range(3, 92, 4), 92}


def packed_layers(rows=8, seam=True):
    """Layers 1 .. 92 as the server builds them: a bank row every 12 layers, DSA attention at 3, 7 .. 91 and 92."""
    from sgl_amd_mono.kimi_k3.gfx950 import kda_layer_host

    out = {}
    for i in range(1, 93):
        before, write = -(-i // BLOCK), i % BLOCK == 0
        opt = k2.K2_OPT | k2.OPT_ROUTE8 | k2.OPT_TABLE_FIRST | (k2.OPT_QUARTERS if seam and not write else 0)
        kk = k2.K2Build(tokens=rows, nblocks=before + write, reset=write, guint=True, opt=opt)
        a = None
        if i not in DSA:
            a = SimpleNamespace(key=kda.KdaPreBuild(
                tokens=rows, qlen=rows, nblocks=before, delta=False, state_len=rows + 3, ring=True, wfmt=kda.W_BF16_TILED,
                write_idx=before if write else -1,
            ))  # fmt: skip
        out[i] = SimpleNamespace(i=i, key=kk, k1=a, fused=kda_layer_host.key_of(a, kk, True), mla=None)
    return out


def test_every_dsa_layer_with_three_kda_layers_behind_it_gets_a_run():
    from sgl_amd_mono.kimi_k3.gfx950 import kda_run_host as host

    runs = host.runs_of(packed_layers())
    assert sorted(runs) == list(range(3, 88, 4))  # 91 and 92 have none behind them; layers 1 and 2 no DSA layer before
    assert [i for i, r in runs.items() if r.key.writes] == list(range(11, 84, 12))
    assert all(r.key.k2.nblocks == -(-(i + 3) // BLOCK) and r.key.loads_done and r.key.x_direct for i, r in runs.items())
    assert len({r.key for r in runs.values()}) == 15
    assert not host.runs_of(packed_layers(seam=False)) and not host.runs_of(packed_layers(rows=6, seam=False))
    assert all(host.leaves(r, (75, 79, 83, 87, 91)) and host.leaves(r, None) for r in runs.values())
    assert not host.leaves(runs[75], (76,)) and host.leaves(runs[75], (78,))


@pytest.mark.parametrize("at, change", [(4, dict(eps=1e-6)), (6, dict(ln_eps=1e-6)), (3, dict(guint=False)), (5, dict(nblocks=2)), (3, dict(ofmt=1))])
def test_a_layer_built_otherwise_keeps_its_own_launch(at, change):
    from sgl_amd_mono.kimi_k3.gfx950 import kda_layer_host
    from sgl_amd_mono.kimi_k3.gfx950 import kda_run_host as host

    layers = packed_layers()
    layers[at].key = msgspec.structs.replace(layers[at].key, **change)
    layers[at].fused = kda_layer_host.key_of(layers[at].k1, layers[at].key, True)
    assert 3 not in host.runs_of(layers) and 7 in host.runs_of(layers)
    layers = packed_layers()
    layers[8].k1.key = dataclasses.replace(layers[8].k1.key, onorm_eps=1e-4)
    assert 7 not in host.runs_of(layers)


@pytest.mark.parametrize("captured, covered, table, taken", [((75, 79), True, True, True), ((77,), True, True, False), ((), False, True, False), ((), True, False, False)])
def test_the_forward_walks_over_a_runs_layers(monkeypatch, captured, covered, table, taken):
    from sgl_amd_mono.kimi_k3 import spec as k3
    from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod
    from sgl_amd_mono.kimi_k3.gfx950 import kda_layer_host, kda_run_host

    batch = SimpleNamespace(residual_stream=None)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.layer_boundary.residual.batch", SimpleNamespace(
        fold=None, set_written=lambda out, b: setattr(b, "residual_stream", out) or out, written_residual=lambda b: b.residual_stream,
    ))  # fmt: skip
    calls = []

    def separate(runner, packed, bank, core, fb):
        if packed.key.reset:
            bank._count_write(None)  # the attention side's, which stands in for itself here
        calls.append(f"k2 {packed.i}")
        return f"out {packed.i}"

    def merged(runner, packed, hidden, bank, state):
        assert hidden == f"out {packed.i - 1}"
        if packed.key.reset:
            bank._count_write(None)
        calls.append(f"merged {packed.i}")
        return f"out {packed.i}"

    def one(runner, run, stream, core, bank, state):
        calls.append(f"run {run.layers[0].i}")
        assert stream == f"out {run.layers[0].i - 1}"
        return (f"out {run.layers[0].i}", f"out {run.layers[-1].i}") if table else None

    monkeypatch.setattr(k1_mod, "covered", lambda *a: covered)
    monkeypatch.setattr(k3, "_launch", separate)
    monkeypatch.setattr(k3, "_check", lambda *a: None)
    monkeypatch.setattr(kda_layer_host, "launch", merged)
    monkeypatch.setattr(kda_run_host, "launch", one)

    class Bank:
        num_valid_blocks = 7

        def _count_write(self, _):
            self.num_valid_blocks += 1

    layers, bank = packed_layers(), Bank()
    model = k3._Built.__new__(k3._Built)
    model.backbone = SimpleNamespace(layers=[None] * 93, attn_bank=SimpleNamespace(current=bank), dspark_layers_to_capture=captured)
    model.runner, model._check, model._plan = None, False, SimpleNamespace(key=SimpleNamespace(rows=8))
    model._k1_state, model._k1_engaged, model._by_width = {}, [], {8: layers}
    model.runs = {8: kda_run_host.runs_of(layers)}
    model._core = lambda layer, packed, hidden, *a: SimpleNamespace(contiguous=lambda: SimpleNamespace(shape=(8, 1536)))
    hidden = batch.residual_stream = "out 74"
    seen = {}
    for i in range(75, 93):
        hidden = seen[i] = model._layer(i, hidden, batch, None)
    assert model._launched is None and bank.num_valid_blocks == 8  # layer 84 wrote one
    assert all(seen[i] == f"out {i}" for i in (*range(75, 92, 4), 78, 82, 86, 90, 92))  # what the draft keeps, what a later launch reads
    assert model._ran == (4 if taken else 3 if captured else 0)  # what the capture's log line reports
    if taken:
        assert calls == ["run 75", "run 79", "run 83", "run 87", "k2 91", "k2 92"]
        assert model._k1_engaged == [i for i in range(75, 93) if i not in DSA]
    elif captured:
        assert calls[:5] == ["k2 75", "merged 76", "merged 77", "merged 78", "run 79"]
    else:
        assert [c for c in calls if c.startswith("k2")][:2] == ["k2 75", "k2 76" if not covered else "k2 79"]


def test_the_four_layer_launch_is_off_by_default():
    from sgl_amd_mono.kimi_k3 import spec

    assert not spec.FOUR_LAYERS and spec._Built.runs == {}


def test_a_server_with_wide_launches_keeps_the_narrow_builds_runs():
    """C4 to C32: steps of more rows take the wide launches, one-request steps the narrow build with its runs."""
    from sgl_amd_mono.kimi_k3 import spec as k3

    narrow = k3._Built.__new__(k3._Built)
    narrow.runs, narrow._by_width, narrow._k1_by_width = {8: "runs"}, {8: "layers"}, {8: "batch"}
    narrow.lm = None  # read by the shim
    built = k3._WideBuilt(narrow, None)
    assert built.runs is narrow.runs and built._by_width is narrow._by_width and k3._WideBuilt._layer is k3._Built._layer


def test_only_the_widths_built_with_the_seam_get_runs():
    """A server that captures several batch sizes builds rows 1 to 8; the seam and the runs are the 8-row step's alone."""
    from sgl_amd_mono.kimi_k3.gfx950 import kda_run_host as host

    assert len(host.runs_of(packed_layers(rows=8))) == 22
    assert not any(host.runs_of(packed_layers(rows=n, seam=False)) for n in (1, 2, 4, 6, 7))

