# SPDX-License-Identifier: Apache-2.0
"""Host side of the DCP8 launches: the memory the ranks write into, and what SGLang's DSA layer calls in place
of its own launches.

Every method SGLang calls returns None to leave the step to SGLang. It decides from shapes, dtypes and what was
built at load, which are the same on every rank: a rank that took the other route would leave its peers waiting."""

from __future__ import annotations

import inspect
import logging
from typing import Callable, NamedTuple, Optional

import torch

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.kimi_k31.gfx950 import dcp8
from sgl_amd_mono.kimi_k31.gfx950.dsa_scores import Scores

logger = logging.getLogger(__name__)

# The attribute SGLang looks up on the attention, its indexer and its DCP decode backend. Not in SGLANG_READS: an
# SGLang without it is refused at build (``refusal``).
HOOK = "_mono_dsa"
HOOKED = (
    "sglang.srt.layers.attention.dsa.dsa_indexer_hip",
    "sglang.srt.layers.attention.dsa.dsa_backend_hip",
    "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm",
)
SGLANG_READS = {
    "srt/layers/quantization/unquant_hip.py": ("a16w16_linear",),
    "srt/layers/attention/dsa/dsa_indexer_hip.py": ("fp4_topk_paged",),
    "srt/layers/attention/dsa/dsa_backend_hip.py": ("forward_triton_dcp_partial",),
    "srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py": (
        "_dcp_fused_project_merge",
    ),
    "srt/models/deepseek_v2.py": ("indexer", "attn_mqa_for_dcp_decode"),
}

# topk.h's kTopK, kMaxRows, kLocalPer * kThreads and kMaxChunks
TOPK, TOPK_ROWS, CHUNK, MAX_CHUNKS = 2048, 384, 16 * 1024, 8
# a row of fewer chunks stays in one block, which reads it in one pass
MIN_CHUNKS = 3

# tail.hip's shapes: heads, latent, the rank's heads and their width
HEADS, LATENT, LOCAL_HEADS, HEAD_DIM = 96, 512, 12, 128
TAIL_BLOCKS = 2 * HEADS
# the rows of a launch on each inbox; up to SPLIT_K_ROWS the projection sums in dsa_bmm96_hip's order, past them
# in torch.bmm's, as SGLang's own steps do
INBOX_ROWS = (96, 144)
SPLIT_K_ROWS = 24

# front.hip's shapes: the normed q, then the outputs of q_b (HEADS x 192) and wq_b
Q_LORA, Q_B, WQ_B, NOPE = 1536, HEADS * 192, 32 * 128, 128
# the row counts whose bytes and time were checked; the kernel takes 1 to 32
FRONT_ROWS = frozenset({6, 8, 12, 16, 18, 24, 30, 32})


def refusal(
    names, attentions, *, dcp_size: int, dcp_comm_backend: str
) -> Optional[str]:
    """Why these DSA attentions cannot run the launches, or None; the same on every rank."""
    from importlib import import_module

    if "joint" in names and "front" not in names:
        return "joint requires front"
    for name in HOOKED:
        if f'"{HOOK}"' not in inspect.getsource(import_module(name)):
            return f"{name} takes no plugin launches"
    if "scores" in names and ".scores(" not in inspect.getsource(
        import_module(HOOKED[0])
    ):
        return f"{HOOKED[0]} scores the index itself"
    if dcp_size != dcp8.WORLD:
        return f"DCP size {dcp_size}, the launches are laid out for {dcp8.WORLD}"
    if dcp_comm_backend != "a2a":
        return f"--dcp-comm-backend {dcp_comm_backend}, they replace a2a"
    if not attentions:
        return "no DSA layer"
    return None


def max_chunks(width: int) -> int:
    """Chunks the longest row of ``width`` logits is selected in."""
    chunks = -(-width // CHUNK)
    return 1 if chunks < MIN_CHUNKS else min(chunks, MAX_CHUNKS)


class TopK:
    """``topk.hip``: this rank's share of the global top 2048 of every row. Building it is collective."""

    def __init__(self, group, rank: int, device: torch.device) -> None:
        ops = dcp8.ops()
        self.rank = rank
        self.data = PeerBuffer(
            ops.topk_data_bytes(), group, rank, dcp8.WORLD, device, cached=True
        )
        self.flags = PeerBuffer(ops.topk_flag_bytes(), group, rank, dcp8.WORLD, device)
        self.addresses = self.data.addresses.cpu(), self.flags.addresses.cpu()
        # the rows' epochs, then the count of full-row pulls
        self.state = torch.zeros(TOPK_ROWS + 1, dtype=torch.int32, device=device)
        self.chunk_flags = torch.zeros(
            TOPK_ROWS * MAX_CHUNKS, dtype=torch.int32, device=device
        )

    @property
    def nbytes(self) -> int:
        return self.data.bytes.numel() + self.flags.bytes.numel()

    def __call__(
        self, *, logits, local_lens, global_lens, page_table, topk: int, page_size: int, out_len
    ) -> Optional[torch.Tensor]:  # fmt: skip
        """[rows, 2048] int32 local KV slots, the row's own winners first and -1 after them; their counts go to
        ``out_len``."""
        if not self.serves(local_lens.shape[0], logits, page_table, topk, out_len):
            return None
        return self.launch(
            dcp8.ops().topk,
            logits,
            local_lens,
            global_lens,
            page_table,
            page_size,
            out_len,
        )

    @staticmethod
    def serves(rows: int, logits, page_table, topk: int, out_len) -> bool:
        return (
            topk == TOPK
            and 0 < rows <= TOPK_ROWS
            and logits.dtype == torch.float32
            and page_table.dtype == torch.int32
            and out_len.dtype == torch.int32
        )

    def launch(
        self, op, logits, local_lens, global_lens, page_table, page_size: int, out_len, *more
    ) -> torch.Tensor:  # fmt: skip
        """``op`` on the select's arguments and ``more``; the slots."""
        rows = local_lens.shape[0]
        out = torch.empty((rows, TOPK), dtype=torch.int32, device=logits.device)
        scores = torch.empty(
            (rows, max_chunks(logits.shape[1]), TOPK),
            dtype=torch.float32,
            device=logits.device,
        )
        op(
            logits,
            local_lens.to(torch.int32).contiguous(),
            scores,
            torch.empty_like(scores, dtype=torch.int32),
            self.chunk_flags,
            MIN_CHUNKS,
            global_lens.to(torch.int32).contiguous(),
            page_table,
            out,
            out_len,
            *self.addresses,
            self.state,
            page_size * dcp8.WORLD,
            self.rank,
            *more,
        )
        return out

    def warm_up(self) -> None:
        device = self.state.device
        ints = lambda *shape: torch.zeros(shape, dtype=torch.int32, device=device)  # noqa: E731
        self(
            logits=torch.zeros((1, 16), device=device),
            local_lens=ints(1) + 1,
            global_lens=ints(1) + dcp8.WORLD,
            page_table=ints(1, 1),
            topk=TOPK,
            page_size=64,
            out_len=ints(1),
        )


def tile_weight(weight: torch.Tensor) -> torch.Tensor:
    """[q_b | wq_b] [22528, 1536] in the order front.hip's MFMAs read it."""
    n = weight.shape[0]
    tiles = weight.reshape(n // 16, 16, Q_LORA // 32, 4, 8).permute(0, 2, 3, 1, 4)
    return tiles.contiguous().view(n, Q_LORA)


class Front:
    """``front.hip``: the index query alone, then ``topk``'s launch with q_b and w_kc beside it.

    SGLang asks for the three outputs at three places. ``query`` returns [q_b | wq_b] with only wq_b's columns
    written; the top-k that must follow writes the others and the absorbed heads, which ``absorbed`` hands over."""

    def __init__(self, topk: TopK, joint: bool = False) -> None:
        self.topk = topk
        self.joint = dcp8.joint_ops().joint_select if joint else None
        self._tiled: dict[int, torch.Tensor] = {}  # by the weight's address
        self._open = self._absorbed = None

    @property
    def nbytes(self) -> int:
        return sum(w.numel() * w.element_size() for w in self._tiled.values())

    def query(self, *, q, weight, w_kc_tiled) -> Optional[torch.Tensor]:
        """[rows, 22528] for the normed ``q`` [rows, 1536] and ``weight`` [q_b | wq_b]. ``w_kc_tiled``: SGLang's
        ``tile_bmm96_weight``."""
        self._none_open("another query")
        if (
            (q.shape[0] not in FRONT_ROWS and not (self.joint and q.shape[0] in range(48, 109, 6)))
            or w_kc_tiled is None
            or w_kc_tiled.shape != (HEADS, LATENT // 16, NOPE // 32, 4, 16, 8)
            or q.shape[1:] != (Q_LORA,)
            or weight.shape != (Q_B + WQ_B, Q_LORA)
            or q.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or not q.is_contiguous()
            or q.data_ptr() % 16
            or not dcp8.ops().front_fits()
        ):
            return None
        if q.shape[0] not in FRONT_ROWS:
            from sglang.srt.layers.quantization.unquant_hip import a16w16_linear

            projected = a16w16_linear(q, weight)
            self._open = projected, w_kc_tiled
            return projected
        tiled = self._tiled.get(weight.data_ptr())
        if tiled is None:
            # made by the forwards SGLang runs ahead of a graph's capture: a graph would make it at every replay
            if torch.cuda.is_current_stream_capturing():
                return None
            tiled = self._tiled[weight.data_ptr()] = tile_weight(weight)
        projected = q.new_empty((q.shape[0], Q_B + WQ_B))
        dcp8.ops().front_query(q, tiled, projected)
        self._open = q, tiled, projected, w_kc_tiled
        return projected

    def select(
        self, *, logits, local_lens, global_lens, page_table, topk: int, page_size: int, out_len
    ) -> Optional[torch.Tensor]:  # fmt: skip
        """``TopK``'s call. It finishes the open query, or is the select alone where there is none."""
        if self._open is None:
            return self.topk(
                logits=logits, local_lens=local_lens, global_lens=global_lens, page_table=page_table,
                topk=topk, page_size=page_size, out_len=out_len,
            )  # fmt: skip
        rows = local_lens.shape[0]
        if rows != self._open[0].shape[0] or not self.topk.serves(
            rows, logits, page_table, topk, out_len
        ):
            self._none_open(f"a top-{topk} of {rows} rows it does not serve")
        operands, self._open = self._open, None
        self._absorbed = logits.new_empty((rows, HEADS, LATENT), dtype=torch.bfloat16)
        return self.topk.launch(
            self.joint if len(operands) == 2 else dcp8.ops().front_select,
            logits, local_lens, global_lens, page_table, page_size, out_len,
            *operands, self._absorbed,
        )  # fmt: skip

    def absorbed(self) -> Optional[torch.Tensor]:
        """[rows, 96, 512]: every head's q_b[..., :128] @ w_kc of the last query, once; None if none was taken."""
        self._none_open("the attention")
        out, self._absorbed = self._absorbed, None
        return out

    def _none_open(self, by: str) -> None:
        if self._open is not None:
            raise RuntimeError(
                f"the DCP8 front's q_b columns are not written yet: its top-k has to run ahead of {by}"
            )


class Inbox(NamedTuple):
    rows: int
    memory: PeerBuffer
    addresses: torch.Tensor
    epochs: torch.Tensor


class Tail:
    """``tail.hip``: V projection, exchange, LSE combine and output gate of up to ``max_rows`` rows (at most 144).
    Building it is collective. The second inbox is allocated only for steps past the first one's rows."""

    def __init__(self, group, rank: int, device: torch.device, max_rows: int) -> None:
        self.rank = rank
        self.inboxes = []
        for i, rows in enumerate(INBOX_ROWS):
            if i > 0 and max_rows <= INBOX_ROWS[i - 1]:
                break
            memory = PeerBuffer(
                dcp8.ops().tail_inbox_bytes(rows), group, rank, dcp8.WORLD, device
            )
            epochs = torch.zeros(TAIL_BLOCKS, dtype=torch.int32, device=device)
            self.inboxes.append(Inbox(rows, memory, memory.addresses.cpu(), epochs))

    @property
    def nbytes(self) -> int:
        return sum(box.memory.bytes.numel() for box in self.inboxes)

    def __call__(
        self, *, partials, lse, w_vc_tiled, base_e: bool, gate
    ) -> Optional[torch.Tensor]:
        """[rows, 96, 512] bf16 partials and their [rows, 96] LSE -> this rank's [rows, 12, 128] bf16 heads, gated
        by [rows, 1536] ``gate`` where it is given. ``w_vc_tiled``: SGLang's ``tile_bmm96_weight``."""
        rows = partials.shape[0]
        box = next((box for box in self.inboxes if rows <= box.rows), None)
        if (
            box is None
            or rows == 0
            or w_vc_tiled is None
            or partials.shape[1:] != (HEADS, LATENT)
            or partials.dtype != torch.bfloat16
            or lse.shape != (rows, HEADS)
            or lse.dtype != torch.float32
        ):
            return None
        if gate is not None:
            if (
                gate.shape != (rows, LOCAL_HEADS * HEAD_DIM)
                or gate.dtype != torch.bfloat16
            ):
                return None
            if gate.stride(1) != 1 or gate.stride(0) % 8 or gate.data_ptr() % 16:
                gate = gate.clone(memory_format=torch.contiguous_format)
        out = partials.new_empty((rows, LOCAL_HEADS, HEAD_DIM))
        dcp8.ops().tail(
            partials,
            w_vc_tiled,
            lse.contiguous(),
            out,
            gate,
            box.addresses,
            box.epochs,
            self.rank,
            base_e,
            4 if rows <= SPLIT_K_ROWS else 1,
        )
        return out

    def warm_up(self) -> None:
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=self.inboxes[0].epochs.device)

        w = zeros(HEADS, HEAD_DIM // 16, LATENT // 32, 4, 16, 8)
        for i, box in enumerate(self.inboxes):
            rows = INBOX_ROWS[i - 1] + 1 if i else 1
            self(
                partials=zeros(rows, HEADS, LATENT),
                lse=zeros(rows, HEADS, dtype=torch.float32),
                w_vc_tiled=w,
                base_e=True,
                gate=zeros(rows, LOCAL_HEADS * HEAD_DIM),
            )


class DsaLaunches:
    """The one object SGLang's DSA layer asks at each of its steps under DCP: the query's projections, the index's
    scores and their top-k, the sparse attention over this rank's KV and the tail. A step without a launch returns None."""

    def __init__(
        self,
        *,
        front: Optional[Front] = None,
        scores: Optional[Callable] = None,
        topk: Optional[Callable] = None,
        attention: Optional[Callable] = None,
        tail: Optional[Callable] = None,
    ) -> None:
        self._front = front
        if front is not None:
            topk = front.select
        self._steps = {
            "scores": scores,
            "query": None if front is None else front.query,
            "topk": topk,
            "attention": attention,
            "tail": tail,
        }
        self._taken: set[tuple[str, int]] = set()

    def install(self, attentions) -> None:
        for attn in attentions:
            for module in (attn, attn.indexer, attn.attn_mqa_for_dcp_decode):
                if module is not None:
                    module.__dict__[HOOK] = self

    def query(self, **step):
        return self._run("query", step["q"].shape[0], step)

    def absorbed(self) -> Optional[torch.Tensor]:
        return None if self._front is None else self._front.absorbed()

    def scores(self, **step):
        return self._run("scores", step["query"].shape[0], step)

    def topk(self, **step):
        return self._run("topk", step["local_lens"].shape[0], step)

    def attention(self, **step):
        return self._run("attention", step["q_nope"].shape[0], step)

    def tail(self, **step):
        return self._run("tail", step["partials"].shape[0], step)

    def _run(self, name: str, rows: int, step: dict):
        launch = self._steps[name]
        out = None if launch is None else launch(**step)
        if launch is not None and (name, rows) not in self._taken:
            self._taken.add((name, rows))
            logger.info(
                "monokernel: %s runs the DSA %s of %d rows under DCP",
                "SGLang" if out is None else "one launch",
                name,
                rows,
            )
        return out


def build(
    names,
    group,
    rank: int,
    device: torch.device,
    max_rows: int,
    attention: Optional[Callable] = None,
    *,
    tokens: int = 0,
    columns: int = 0,
) -> DsaLaunches:
    """The launches named ("front", "scores", "topk", "tail"), warmed up, beside an ``attention`` built elsewhere; the
    front brings the top-k. Collective over the DCP group, outside any graph capture. For the scores, ``tokens``: rows a
    request; ``columns``: pages of this rank a request's block table holds."""
    steps = {}
    if "scores" in names:
        steps["scores"] = Scores(tokens, max_rows // tokens, columns, device)
    if "topk" in names or "front" in names:
        steps["topk"] = TopK(group, rank, device)
    if "tail" in names:
        steps["tail"] = Tail(group, rank, device, max_rows)
    for step in steps.values():
        step.warm_up()
    torch.cuda.synchronize(device)
    logger.info(
        "monokernel: DCP8 DSA launches built: %s",
        ", ".join(f"{n} ({s.nbytes / 2**20:.1f} MiB)" for n, s in steps.items()),
    )
    if "front" in names:
        steps["front"] = Front(steps["topk"], joint="joint" in names and tokens == 6)
    return DsaLaunches(attention=attention, **steps)
