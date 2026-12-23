# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.
"""Raw AMD buffer loads and stores, with the hardware's bounds check.

From FlyDSL's ``kernels/common/buffer_ops.py`` (ROCm/FlyDSL#880), which its wheel does not ship, by way of aiter's
copy: the operations this package's kernels use, in the same order, so a kernel traces to the same IR on either."""

import inspect
import os

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.extras import types as T
from flydsl.expr.meta import dsl_loc_tracing
from flydsl.runtime.device import is_rdna_arch

# FlyDSL has had the cache policy as an i32 operand and as an attribute
_AUX_IS_ATTRIBUTE = (
    inspect.signature(fx.rocdl.RawPtrBufferLoadOp).parameters["aux"].kind
    is inspect.Parameter.KEYWORD_ONLY
)
MAX_BYTES = 0xFFFFFFFF


def _flags():
    """The descriptor's word 3 as LLVM's ``makeBufferRsrc`` fills it: DATA_FORMAT 7 and NUM_FORMAT 4 (they must not
    be 0); on RDNA also reserved bit 24 and OOB_SELECT 2."""
    flags = (7 << 12) | (4 << 15)
    if is_rdna_arch(os.environ.get("FLYDSL_GPU_ARCH")):
        flags |= (1 << 24) | (2 << 28)
    return flags


def _unwrap(value):
    """The MLIR value behind a FlyDSL number or wrapper."""
    if hasattr(value, "ir_value") and not isinstance(value, ir.Value):
        return value.ir_value()
    for _ in range(10):
        if isinstance(value, ir.Value):
            break
        if hasattr(value, "_value"):
            value = value._value
        elif hasattr(value, "value"):
            value = value.value
        else:
            break
    return value


def _aux(cache_modifier):
    if _AUX_IS_ATTRIBUTE:
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), cache_modifier)
    return fx.Int32(cache_modifier).ir_value()


@dsl_loc_tracing
def _ptr8_to_v4i32(rsrc) -> ir.Value:
    """A descriptor (!llvm.ptr<8>) as the <4 x i32> the scalar ``s.buffer.load`` intrinsic takes."""
    i128 = ir.IntegerType.get_signless(128)
    v4i32 = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
    return llvm.bitcast(v4i32, llvm.ptrtoint(i128, _unwrap(rsrc)))


@dsl_loc_tracing
def create_buffer_resource_from_addr(addr_i64, *, num_records_bytes=None) -> ir.Value:
    """The descriptor (!llvm.ptr<8>) of the memory at a raw 64-bit address; accesses past ``num_records_bytes`` (an
    int or a traced value; None: the largest) load 0 and store nothing."""
    ptr_type = fx.PointerType.get(T.i8(), fx.AddressSpace.Generic, 1)
    base = fx.to_llvm_ptr(fx.inttoptr(ptr_type, _unwrap(addr_i64)))
    flags = fx.Int32(_flags()).ir_value()
    stride = fx.Int16(0).ir_value()
    if num_records_bytes is None:
        size = fx.Int64(MAX_BYTES).ir_value()
    elif isinstance(num_records_bytes, int):
        size = fx.Int64(max(0, min(int(num_records_bytes), MAX_BYTES))).ir_value()
    else:
        size = fx.Int64(_unwrap(num_records_bytes)).ir_value()
    return fx.rocdl.make_buffer_rsrc(
        ir.Type.parse("!llvm.ptr<8>"), base, stride, size, flags
    )


@dsl_loc_tracing
def buffer_load(
    rsrc,
    offset,
    vec_width: int = 4,
    dtype=None,
    mask=None,
    cache_modifier: int = 0,
    soffset_bytes=None,
    is_scalar: bool = False,
) -> ir.Value:
    """``vec_width`` elements of ``dtype`` (None: f32) from element ``offset``.

    ``mask``: a lane without it loads 0. ``soffset_bytes`` goes into the instruction's scalar offset. ``is_scalar``:
    an ``s_buffer_load`` of 1, 4, 8 or 16 i32 into SGPRs, for a wave-uniform offset; no mask and no scalar offset."""
    if is_scalar:
        if vec_width not in (1, 4, 8, 16):
            raise ValueError(f"a scalar buffer load of {vec_width} words")
        if mask is not None or soffset_bytes is not None:
            raise ValueError("a scalar buffer load takes no mask or soffset_bytes")
        dtype = T.i32()
    elif dtype is None:
        dtype = T.f32()
    elif hasattr(dtype, "ir_type"):
        dtype = dtype.ir_type
    # the instruction counts bytes; an i64 offset is truncated, a narrower one sign-extended
    offset = fx.Int32(_unwrap(offset))
    offset = offset * (dtype.width // 8)
    if mask is not None:
        offset = fx.Boolean(_unwrap(mask)).select(offset, 0x7FFFFFFF)
    result = dtype if vec_width == 1 else ir.VectorType.get([vec_width], dtype)
    if is_scalar:
        words = _ptr8_to_v4i32(rsrc)
        policy = fx.Int32(cache_modifier).ir_value()
        suffix = "i32" if vec_width == 1 else f"v{vec_width}i32"
        return llvm.call_intrinsic(
            result,
            f"llvm.amdgcn.s.buffer.load.{suffix}",
            [words, offset.ir_value(), policy],
            [],
            [],
        )
    soffset = fx.Int32(0 if soffset_bytes is None else _unwrap(soffset_bytes))
    soffset = soffset.ir_value()
    aux = _aux(cache_modifier)
    return fx.rocdl.raw_ptr_buffer_load(
        result, rsrc, offset.ir_value(), soffset, aux=aux
    )


@dsl_loc_tracing
def buffer_store(
    data,
    rsrc,
    offset,
    mask=None,
    cache_modifier: int = 0,
    *,
    soffset_bytes=None,
    offset_is_bytes: bool = False,
):
    """Store ``data`` (a scalar or a vector) at element ``offset``, or at byte ``offset`` with ``offset_is_bytes``.
    A lane without ``mask`` stores nothing."""
    data, rsrc = _unwrap(data), _unwrap(rsrc)
    offset = fx.Int32(_unwrap(offset))
    if not offset_is_bytes:
        element = getattr(data.type, "element_type", data.type)
        offset = offset * (element.width // 8)
    if mask is not None:
        offset = fx.Boolean(_unwrap(mask)).select(offset, 0x7FFFFFFF)
    soffset = fx.Int32(0 if soffset_bytes is None else _unwrap(soffset_bytes))
    soffset = soffset.ir_value()
    aux = _aux(cache_modifier)
    fx.rocdl.raw_ptr_buffer_store(data, rsrc, offset.ir_value(), soffset, aux=aux)
