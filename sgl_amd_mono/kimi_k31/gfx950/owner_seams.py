import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl

from sgl_amd_mono.common import buffer_ops as bo
from sgl_amd_mono.common.ops import CM_SYS, rsrc
from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.common.sync import Agrees
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp
from sgl_amd_mono.kimi_k31.gfx950.pre_attn import H, SL, TP
from sgl_amd_mono.kimi_k31.gfx950.stages import coll
from sgl_amd_mono.kimi_k31.gfx950.stages.owner_attnres import attnres_row
from sgl_amd_mono.kimi_k31.gfx950.stages.moe_front import _fine


@flyc.jit
def _seam(
    c,
    row,
    m,
    rb,
    ct,
    nvb,
    nbk,
    prefix_out,
    bank,
    cw,
    w_in,
    eps,
    pdone,
    red,
    write,
    capture=False,
    wait=True,
    gcache=None,
    nc=0,
):
    tid = c["tid"]
    if const_expr(wait):
        if tid < ct:
            c["poll"]([(pdone, (row // rb) * ct + tid, 1)], wave_agrees=Agrees.OWN_ADDRESS)
        gpu.barrier()
        _fine(c, "as in")
    rank = c["rank"]
    ags = [c["ag_of"](p) for p in range(TP)]

    def emit(q, live, vec):
        if live:
            for p in range_constexpr(TP):
                bo.buffer_store(
                    vec,
                    rsrc(ags[p].value),
                    (row * H + rank * SL + 8 * q) // 2,
                    cache_modifier=CM_SYS,
                )

    cap_mode = "attn_res" if capture is True else (capture or None)
    assert cap_mode in (None, "attn_res", "prefix"), capture
    emit_mixed = None
    emit_prefix = None
    if const_expr(cap_mode is not None):
        caps = [c["cap_of"](p) for p in range(TP)]

        def _emit_cap(q, live, vec):
            if live:
                for p in range_constexpr(TP):
                    bo.buffer_store(
                        vec,
                        rsrc(caps[p].value),
                        (row * H + rank * SL + 8 * q) // 2,
                        cache_modifier=CM_SYS,
                    )

        if const_expr(cap_mode == "prefix"):
            emit_prefix = _emit_cap
        else:
            emit_mixed = _emit_cap

    attnres_row(
        c,
        row,
        m,
        SL,
        nvb,
        nbk,
        prefix_out,
        bank,
        cw,
        w_in,
        eps,
        eps,
        red,
        emit,
        write,
        0,
        emit_mixed,
        emit_prefix=emit_prefix,
        gcache=gcache,
        nc=nc,
    )
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    coll.put_each_peer(
        c,
        [("agf", rank * m + row, fx.Int32(1))]
        + ([("capf", rank * m + row, fx.Int32(1))] if cap_mode is not None else []),
    )
    coll.issued(c)


@flyc.jit
def _seam_row(
    c,
    row,
    m,
    sl,
    rb,
    ct,
    nvb,
    nbk,
    res_out,
    bank,
    cw,
    w_o,
    eps,
    pdone,
    red,
    write,
    tl_on,
    tls,
    first,
    bank_cm=0,
    ldo=0,
    gcache=None,
    nc=0,
):
    """The MLP AttnRes seam of one row (``attnres.attnres_row``) once its band's
    pieces are in; the normalized slice goes to every rank's gather region, then
    (this rank, row) is flagged on every rank."""
    tid = c["tid"]
    if const_expr("rs_row" in c):
        if tid < ct * TP:
            piece = (row // rb) * ct + tid % ct
            c["poll"]([(c["fl_own"], (tid // ct) * BLOCKS + piece, 1)], wave_agrees=Agrees.OWN_ADDRESS)
    else:
        if tid < ct:
            c["poll"]([(pdone, (row // rb) * ct + tid, 1)], wave_agrees=Agrees.OWN_ADDRESS)
    gpu.barrier()
    if first:
        stamp(tl_on, tls, tid, 5)
    _fine(c, "ms in")
    rank = c["rank"]
    ags = [c["ag_of"](p) for p in range(TP)]

    def emit(q, live, vec):
        if live:
            for p in range_constexpr(TP):
                bo.buffer_store(
                    vec,
                    rsrc(ags[p].value),
                    (row * TP * sl + rank * sl + 8 * q) // 2,
                    cache_modifier=CM_SYS,
                )

    attnres_row(
        c,
        row,
        m,
        sl,
        nvb,
        nbk,
        res_out,
        bank,
        cw,
        w_o,
        eps,
        eps,
        red,
        emit,
        write,
        bank_cm,
        None,
        ldo,
        gcache=gcache,
        nc=nc,
    )
    if first:
        stamp(tl_on, tls, tid, 6)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    coll.put_each_peer(c, [("agf", rank * m + row, fx.Int32(1))])
    coll.issued(c)
