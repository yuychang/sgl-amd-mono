# SPDX-License-Identifier: Apache-2.0
"""Run a FlyDSL launch: compiled at its first call, through the compiled callable from then on."""

import flydsl.compiler as flyc
from flydsl._mlir import ir
from flydsl.utils import env


def _compile_and_run(launch, *args):
    """``flyc.compile``: compiles and runs the launch and returns its compiled callable (None in compile-only mode)."""
    try:
        return flyc.compile(launch, *args)
    except Exception:
        # a failed compile leaves its MLIR context entered, and a retry would trace into it
        try:
            while ir.Context.current is not None:
                ir.Context.current.__exit__(None, None, None)
        except Exception:
            pass
        raise


def _run_compiled(launch, *args) -> None:
    """Run ``launch``. FlyDSL traces a launch at every call of its own; the callable kept on ``launch`` does not.
    In compile-only mode (``COMPILE_ONLY``) it compiles, runs nothing and keeps nothing."""
    if env.compile.compile_only:
        _compile_and_run(launch, *args)
        return
    compiled = getattr(launch, "_cf", None)
    if compiled is not None:
        compiled(*args)
        return
    launch._cf = _compile_and_run(launch, *args)
