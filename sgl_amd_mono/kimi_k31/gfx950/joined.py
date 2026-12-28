from copy import copy

import torch

from sgl_amd_mono.common.launch import _run_compiled


def entrance(wide, index):
    first = copy(wide.layers[2])
    assert first.t1 and first.up_norm
    target = wide.bb.layers[index]
    moe = wide.bb.layers[index - 1].mlp
    first.w = dict(first.w)
    first.w['cw_a'] = (target.self_attention_res_norm.weight.float() * target.self_attention_res_proj.weight.view(7168).float()).contiguous()
    first.w['w_in'] = target.input_layernorm.weight
    first.w['w_up'] = moe.routed_expert_up_proj.weight[wide.cols]
    first.w['bias'] = torch.cat([first.w['bias'][:896], moe.routed_expert_norm.weight.float()])
    assert first.w['w_up'].shape == (896, 3584) and first.w['w_up'].is_contiguous()
    return first


class Joined:
    def __init__(self, wide, rows):
        device = wide.device
        self.rows = rows
        self.entrances = {index: entrance(wide, index) for index in wide.dsa_layers}
        self.norm = torch.empty((rows, 7168), dtype=torch.bfloat16, device=device)
        self.partial = torch.empty((4, rows, 3808), dtype=torch.float32, device=device)
        self.qkv = torch.empty((rows, 3808), dtype=torch.bfloat16, device=device)

    def enter(self, wide, index, buffers, ping):
        target = wide.dsa_layers[index]
        count = wide.bb.attn_bank.require().num_valid_blocks
        assert count == target.nvb and target.pre_w is None
        params = self.entrances[index]
        variant = dict(nvb_a=count, nvb_m=count, write_a=False, capture='prefix', t1=True, restart=False)
        function = wide._build_launch(params, self.rows, 6, variant, buffers['cfg'], gram_cached=(count, count), projection=True)
        args = list(wide._launch_args(params, self.rows, buffers, buffers['mid'], ping, index - 1))
        matrix = target.layer.self_attn.dsa_front.weight
        assert matrix.shape == (3808, 7168) and matrix.is_contiguous() and matrix.dtype == torch.bfloat16
        args[9], args[10], args[13] = matrix.data_ptr(), self.partial.data_ptr(), self.qkv.data_ptr()
        args[20] = self.norm.data_ptr()
        _run_compiled(function, *args, torch.cuda.current_stream())
        return buffers['cap']
