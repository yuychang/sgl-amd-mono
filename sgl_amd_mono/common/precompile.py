# SPDX-License-Identifier: Apache-2.0
"""Compile a FlyDSL launch ahead of its first call, without running it."""

import inspect
import os

import torch


def compile_only(launch, args=None) -> None:
    """Compile a launch for this process without running it (FlyDSL's compile-only
    mode, for the one call); the first real call then only loads the code. ``args``: its
    arguments but the stream, for a launch that takes more than numbers."""
    if args is None:
        names = inspect.signature(launch.func).parameters
        args = [0] * len([n for n in names if n != "stream"])
    # FlyDSL's documented compile-without-launch switch: the compile_only=True keyword
    # of flyc.compile needs FlyDSL >= 0.5.1, newer than the one in SGLang's ROCm image.
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        launch(*args, stream=torch.cuda.current_stream())
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old
