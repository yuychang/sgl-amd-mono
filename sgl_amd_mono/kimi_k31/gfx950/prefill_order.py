"""Derive the native 8-way sum on synthetic operands only.

Each lane has a small addend and two other ranks have +1024 and -1024.
In a BF16 chain, the small addend survives iff both large addends were
already consumed. Trying the 21 pairs gives C(k,2) at position k, unique
except for the exchangeable first two ranks. All 21 surviving in every
lane selects AITER's BF16 reduce-scatter (FP32 register sum in rank order).
The selector is shared by 256 consecutive elements. Every selected width
must also agree byte-for-byte with native reductions of unrelated data.
"""

from itertools import combinations

import torch
import torch.distributed as dist


def witness(rank, device):
    values = []
    for left, right in combinations(range(1, 8), 2):
        row = [0] * 8
        row[rank] = 1
        row[(rank - left) % 8] = 1024
        row[(rank - right) % 8] = -1024
        values.append(row)
    values += [[0] * 8] * 11
    return torch.tensor(values, device=device, dtype=torch.bfloat16)


def decode_groups(observed):
    counts = observed.view(-1, 32, 8)[:, :21].sum(1, dtype=torch.float32)
    ranks, order = counts.sort(1)
    distances = torch.tensor([0,0,1,3,6,10,15,21], dtype=counts.dtype, device=counts.device)
    shifts = torch.arange(0, 24, 3, device=counts.device, dtype=torch.int32)
    single_round = (ranks == 21).all(1)
    valid = single_round | (ranks == distances).all(1)
    bits = (order.int() << shifts).sum(1, dtype=torch.int32)
    return torch.where(single_round, -1, bits), valid.all()


def calibrate(group, device, widths, sum_parts, repeats=2):
    rank = group.rank_in_group
    pattern = witness(rank, device)
    generator = torch.Generator(device=device).manual_seed(30897 + rank)
    source = torch.empty((max(widths) * 8,3584), device=device, dtype=torch.bfloat16)
    reference = torch.empty_like(source[:max(widths)])
    received = torch.empty_like(source)
    output = torch.empty_like(reference)
    candidates, failures = [], []
    for rows in widths:
        original = source[:rows * 8]
        original.view(-1,32,8).copy_(pattern)
        ref, parts, actual = reference[:rows], received[:rows * 8], output[:rows]
        ref.fill_(float('nan'))
        group.reduce_scatter_tensor(ref, original)
        code, valid = decode_groups(ref)
        candidates.append(code)
        failed = ~valid
        for iteration in range(repeats):
            original.normal_(generator=generator)
            if iteration % 2:
                original[::2].mul_(16.)
            ref.fill_(float('nan'))
            parts.fill_(float('nan'))
            actual.fill_(float('nan'))
            group.reduce_scatter_tensor(ref, original)
            dist.all_to_all_single(parts, original, group=group.device_group)
            sum_parts(parts, code, actual)
            failed = failed | (actual.view(torch.int16) != ref.view(torch.int16)).any()
        failures.append(failed)
    status = torch.stack(failures).int()
    dist.all_reduce(status, op=dist.ReduceOp.MAX, group=group.device_group)
    return {width:plan for width, plan, bad in zip(widths,candidates,status.tolist()) if not bad}
