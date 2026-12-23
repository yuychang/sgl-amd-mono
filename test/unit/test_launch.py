# SPDX-License-Identifier: Apache-2.0
"""``common.launch._run_compiled`` compiles a launch once, and what the kernels are called."""

from types import SimpleNamespace

import pytest

launch = pytest.importorskip("sgl_amd_mono.common.launch")


@pytest.fixture
def compiles(monkeypatch):
    """Stand in for FlyDSL's compiler: a list of its calls and of its callables' calls."""
    seen = []

    def compile_(fn, *args):
        seen.append(("compile", fn.name, args))
        if launch.env.compile.compile_only:
            return None
        return lambda *a: seen.append(("run", fn.name, a))

    monkeypatch.setattr(launch.flyc, "compile", compile_)
    monkeypatch.delenv("COMPILE_ONLY", raising=False)
    return seen


def test_a_launch_is_compiled_at_its_first_call_only(compiles):
    # flyc.compile runs the launch it compiles, so the first call is not run again
    a, b = SimpleNamespace(name="a"), SimpleNamespace(name="b")
    launch._run_compiled(a, 1, 2)
    launch._run_compiled(a, 3, 4)
    launch._run_compiled(b, 5)
    launch._run_compiled(a, 6, 7)
    assert compiles == [
        ("compile", "a", (1, 2)),
        ("run", "a", (3, 4)),
        ("compile", "b", (5,)),
        ("run", "a", (6, 7)),
    ]


def test_compile_only_mode_keeps_no_callable(compiles, monkeypatch):
    a = SimpleNamespace(name="a")
    monkeypatch.setenv("COMPILE_ONLY", "1")
    launch._run_compiled(a, 0)
    monkeypatch.delenv("COMPILE_ONLY")
    launch._run_compiled(a, 1)
    launch._run_compiled(a, 2)
    assert [c[0] for c in compiles] == ["compile", "compile", "run"]


def test_a_failed_compile_is_tried_again(compiles, monkeypatch):
    a, compile_ = SimpleNamespace(name="a"), launch.flyc.compile

    def fails(fn, *args):
        raise RuntimeError("no register")

    monkeypatch.setattr(launch.flyc, "compile", fails)
    with pytest.raises(RuntimeError, match="no register"):
        launch._run_compiled(a, 1)
    monkeypatch.setattr(launch.flyc, "compile", compile_)
    launch._run_compiled(a, 2)
    assert compiles == [("compile", "a", (2,))]


def test_the_rocm_codegen_is_not_asked_for_a_launch_compiled_by_its_first_call():
    from sgl_amd_mono.common import rocm_codegen

    def asked_from(path):
        scope = {"asked": rocm_codegen._from_repo}
        exec(compile("found = asked()", str(path), "exec"), scope)
        return scope["found"]

    assert asked_from(launch.__file__) is False
    assert asked_from(launch.__file__.replace("launch.py", "precompile.py")) is True


def test_a_kernel_symbol_has_no_hyphen_and_shows_a_bool_as_a_digit():
    from sgl_amd_mono.common.epoch import kernel_symbol

    assert kernel_symbol("k", m=16, w=True, x=-1) == "_ZN5aiter12k_m16_w1_x_1E"
