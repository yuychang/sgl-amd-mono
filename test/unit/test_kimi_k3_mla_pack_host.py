"""The packed MLA front's tables (mla_pack_host): one a layer and set of targets, filled in an eager forward,
kept once a graph holds it; and a query SGLang did not take is an error."""

from types import SimpleNamespace as NS

import pytest
import torch

from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pack_host as host
from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp

ROWS = 8
KEY = mp.MlaPreBuild(tokens=ROWS, nblocks=4, write_idx=-1, qn=True, tiled=True)


def indexer(shape=(mp.IK,), dtype=torch.float32):
    return NS(k_norm=NS(weight=torch.ones(shape, dtype=dtype), bias=torch.zeros(shape, dtype=dtype), variance_epsilon=1e-6), softmax_scale=128**-0.5)  # fmt: skip


def targets(**new):
    t = dict(
        k_nw=torch.ones(mp.IK), k_nb=torch.zeros(mp.IK), loc=torch.arange(1, ROWS + 1),
        k_payload=torch.zeros(2, 4096, dtype=torch.uint8), k_scale=torch.zeros(2, 256, dtype=torch.uint8),
        kv=torch.zeros(128, mp.KV_ROW, dtype=torch.uint8),
    )  # fmt: skip
    return t | new


@pytest.fixture
def pack(monkeypatch):
    capturing = NS(on=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing.on)
    p = host.MlaPack({3: host.pack_key(KEY, indexer())}, ROWS, torch.device("cpu"))
    p.capturing = capturing
    return p


def test_key_only_for_the_covered_indexer():
    key = host.pack_key(KEY, indexer())
    assert key.pack and key.k_eps == 1e-6 and key.q_scale == 128**-0.5 and key.nblocks == KEY.nblocks
    assert host.pack_key(KEY, indexer(dtype=torch.bfloat16)) is None
    assert host.pack_key(KEY, indexer(shape=(64,))) is None
    assert host.pack_key(mp.MlaPreBuild(tokens=ROWS, nblocks=4, write_idx=-1, qn=True), indexer()) is None


def test_table_holds_the_targets_in_the_kernels_order(pack):
    t = targets()
    table = pack.table(3, t).tolist()
    payload, scale, weights = pack.query
    want = dict(q_payload=payload, q_scale=scale, q_weights=weights, **t)
    assert table == [want[n].data_ptr() for n in mp.PACK_ARGS]
    assert scale.shape == (ROWS, 1, 4, 16, 4) and weights.shape == (ROWS, mp.IW, 1)


def test_a_capture_uses_only_a_table_filled_before_it(pack):
    t = targets()
    pack.capturing.on = True
    assert pack.table(3, t) is None
    pack.capturing.on = False
    table = pack.table(3, t)
    pack.capturing.on = True
    assert pack.table(3, t) is table
    assert pack.table(3, targets()) is None


def test_a_captured_table_outlives_the_eager_ones(pack):
    t = targets()
    first = pack.table(3, t)
    pack.capturing.on = True
    pack.table(3, t)
    pack.capturing.on = False
    keep = [targets() for _ in range(3 * host.SPARE_TABLES)]
    for other in keep:
        pack.table(3, other)
    assert len(pack._tables[3]) == host.SPARE_TABLES + 1
    assert pack.table(3, t) is first
