from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.kimi_k31.gfx950.rows import dsa


def attention():
    indexer = SimpleNamespace(
        index_topk=2048,
        n_heads=32,
        head_dim=128,
        num_init_tokens=0,
        num_local_tokens=0,
        linear_gate=None,
        sampled_prefill_topk=None,
        softmax_scale=128**-0.5,
    )
    attn = SimpleNamespace(
        indexer=indexer, attn_mqa=SimpleNamespace(scaling=192**-0.5, v_head_dim=512), layer_id=7
    )
    return dsa.RowsAttention(attn, None, 3, None, None)


@pytest.mark.parametrize('keys,expected', [(32767, False), (32768, True), (307200, True), (1 << 24, False)])
def test_filter_bounds(keys, expected):
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    meta = SimpleNamespace(indexer_seq_lens_cpu=torch.tensor([keys]), topk_indices_offset=torch.zeros(2))
    module = attention()
    ragged = DSAIndexerMetadata(meta, TopkTransformMethod.RAGGED)
    assert module._filter_usable(ragged) == expected
    assert not module._filter_usable(DSAIndexerMetadata(meta, TopkTransformMethod.PAGED))
    assert not module._filter_usable(DSAIndexerMetadata(meta, TopkTransformMethod.RAGGED, force_unfused_topk=True))
    module.attn.indexer.num_local_tokens = 1
    assert not module._filter_usable(ragged)


def test_filter_inputs_are_local_but_keys_and_offsets_are_global(monkeypatch):
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip

    keys = torch.empty(50000, 68, dtype=torch.uint8)
    start = torch.tensor([0, 0, 12500, 12500, 12500], dtype=torch.int32)
    end = start + torch.tensor([12499, 12500, 37498, 37499, 37500], dtype=torch.int32)
    offsets = torch.tensor([12, 12, 12536, 12536, 12536], dtype=torch.int32)
    metadata = SimpleNamespace(
        get_indexer_kvcache_range=lambda: (start, end),
        get_indexer_seq_len_cpu=lambda: [12500, 37500],
        attn_metadata=SimpleNamespace(topk_indices_offset=offsets),
    )

    def gather(layer_id, meta, table, lengths, *, raw_rows):
        assert raw_rows and layer_id == 7 and meta is metadata
        assert lengths == [12500, 37500]
        return keys

    monkeypatch.setattr(dsa_indexer_hip, 'fp4_dcp_gather_index_k', gather)
    args = attention()._filter_args(metadata, None, None, None, slice(1, 4))
    assert args['kv_rows'] is keys
    assert args['ks'].tolist() == [0, 12500, 12500]
    assert args['ke'].tolist() == [12500, 49998, 49999]
    assert args['offsets'].tolist() == [12, 12536, 12536]


@pytest.mark.parametrize('enabled,topk', [(False, 2048), (True, 1024), (True, 2048)])
def test_pair_keeps_one_index_row_per_query(monkeypatch, enabled, topk):
    from sglang.kernels.ops.attention.dsa import triton_sparse_mla

    monkeypatch.setattr(dsa, 'OPTIONS', frozenset(['pair']) if enabled else frozenset())
    backend = SimpleNamespace(forward_metadata=SimpleNamespace(max_seq_len_k=50000))
    monkeypatch.setattr(dsa, 'dsa_backend', lambda batch: backend)
    query = torch.empty(7, 96, 512, dtype=torch.bfloat16)
    rope = torch.empty(7, 96, 192, dtype=torch.bfloat16)[:, :, 128:]
    keys = torch.empty(2048, 1, 656, dtype=torch.uint8)
    ids = torch.arange(7 * topk, dtype=torch.int32).view(7, topk)

    def paired(q_nope, q_rope, cache, top, scale):
        assert enabled and topk == 2048 and top is ids
        return q_nope

    def original(**kwargs):
        assert not enabled or topk != 2048
        assert torch.equal(kwargs['indices'][:, 0], ids.repeat_interleave(6, 0))
        return kwargs['q_nope'].unsqueeze(0)

    monkeypatch.setattr(dsa, 'paired_sparse', paired)
    monkeypatch.setattr(triton_sparse_mla, 'triton_sparse_mla_fwd', original)
    result = attention()._sparse(query, rope, keys, ids, None)
    assert result.data_ptr() == query.data_ptr() and result.shape == query.shape


def test_invalid_option_combinations_fail_before_allocating(monkeypatch):
    for options in (['overlap'], ['bad-option']):
        monkeypatch.setattr(dsa, 'OPTIONS', frozenset(options))
        with pytest.raises(ValueError, match='unsupported K31'):
            dsa.install([], None, torch.device('cpu'))
