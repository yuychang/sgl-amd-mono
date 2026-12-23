# SPDX-License-Identifier: Apache-2.0
"""SGLang's all-gather of a KDA run's exit stream on eight gfx950 GPUs: over this package's peer memory it gives the
bytes it gives over aiter's, eagerly and in a replayed graph."""

import socket

import pytest
import torch
import torch.distributed as dist

WORLD, H, SPLITS, BANK_ROWS = 8, 7168, 7, 9
BF = torch.bfloat16
# rows, bank rows read, a prefix to add, the slice's own GEMM instead of split-K partials, the stream written to the bank
CASES = (
    (1, 1, False, False, False),
    (8, 3, True, False, True),
    (48, 8, True, False, False),
    (66, 5, True, True, True),
    (144, 8, True, True, False),
    (384, 2, False, True, True),
)
LAUNCHES = 6  # back to back: they alternate the halves of the scratch, and a rank may run one ahead

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < WORLD
    or not torch.version.hip
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    reason="needs eight gfx950 GPUs",
)


def _idle():
    torch.cuda.synchronize()
    dist.barrier()


def _differing(got, want) -> int:
    n = sum(
        int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
        for a, b in zip(got, want, strict=True)
    )
    total = torch.tensor([n])
    dist.all_reduce(total)
    return int(total)


def _check(rank, device, comms, rows, nvb, has_prefix, projected, write) -> None:
    from sglang.kernels.ops.attention import k3_attn_res_read_hip as hip

    def tensor(*shape, dtype=BF):
        return torch.empty(shape, dtype=dtype, device=device)

    part = tensor(rows, H // WORLD) if projected else tensor(SPLITS, rows, H // WORLD, dtype=torch.float32)  # fmt: skip
    sq = None if projected else tensor(SPLITS, rows, dtype=torch.float32)
    shared, prefix, bank0 = tensor(rows, H), tensor(rows, H), tensor(rows, BANK_ROWS, H)
    cw, ow = tensor(H, dtype=torch.float32), tensor(H, dtype=torch.float32)
    # the outputs are allocated in the call: it finds these blocks again, full of a pattern
    stale = [(rows, H)] * (2 * LAUNCHES)

    def refill(seed):
        """The same rows on every rank, its own partials: launch i reads them scaled by i + 1."""
        gen = torch.Generator(device=device).manual_seed(seed)
        for t in (shared, prefix, bank0, cw, ow):
            t.normal_(generator=gen)
        part.normal_(generator=gen.manual_seed(100 * seed + rank))
        if sq is not None:
            sq.uniform_(100.0, 900.0, generator=gen)

    def launches(comm):
        out = []
        for i in range(LAUNCHES):
            bank = bank0.clone()
            normed, stream = hip.gather_tail_attn_res_read(
                part * (i + 1), sq, shared, prefix if has_prefix else None, 1e-5, bank, nvb, cw, ow, 1e-5, 1e-5, comm,
                write_bank=write,
            )  # fmt: skip
            out += [normed, stream, bank]
        return out

    def spoil():
        torch.cuda.empty_cache()
        blocks = [tensor(*shape).fill_(-7.25) for shape in stale]
        torch.cuda.synchronize()
        del blocks

    name = f"rows {rows} nvb {nvb} prefix {has_prefix} projected {projected} write {write}"  # fmt: skip
    refill(1)
    spoil()
    want = launches(comms["aiter"])
    _idle()
    spoil()
    bad = _differing(launches(comms["own"]), want)
    _idle()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = launches(comms["own"])
    for seed in (2, 3):
        refill(seed)
        want = launches(comms["aiter"])
        assert _differing(replayed, want), f"{name}: the control passed"
        _idle()
        graph.replay()
        torch.cuda.synchronize()
        bad += _differing(replayed, want)
    if rank == 0:
        print(f"CHECK gather {name}: bytes differing {bad}", flush=True)
    assert bad == 0, name


def _run(rank: int, port: int) -> None:
    from sglang.kernels.ops.communication.k3_ll_comm_hip import create_ll_comm

    from sgl_amd_mono.kimi_k31.spec import gather_comm

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)  # fmt: skip
    group = dist.new_group(backend="gloo")
    comms = {"aiter": create_ll_comm(group, device), "own": gather_comm(group, rank, device)}  # fmt: skip
    assert comms["aiter"] is not None
    assert not set(comms["aiter"].scratch.tolist()) & set(comms["own"].scratch.tolist())
    with torch.inference_mode():
        for case in CASES:
            _check(rank, device, comms, *case)
    _idle()
    dist.destroy_process_group()


def test_the_gather_gives_the_same_bytes_over_our_memory():
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(_run, args=(port,), nprocs=WORLD)
