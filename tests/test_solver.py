"""求解器参数构造与命令传递测试（不需要 ArmGS 二进制）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "apps"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import solve as solve_app  # noqa: E402
from handeye import geometry, solver  # noqa: E402


def test_initial_translation_is_metres():
    args = argparse.Namespace(initial="0.065,0,0,0,0,0", initial_yaml="")
    T = solve_app._initial(args)
    assert T is not None
    assert np.allclose(T[:3, 3], [0.065, 0.0, 0.0], atol=1e-12)


def test_initial_rotation_is_radians():
    args = argparse.Namespace(initial="0,0,0,0,0,1.5707963267948966", initial_yaml="")
    T = solve_app._initial(args)
    assert T is not None
    assert np.allclose(T[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-9)


def test_initial_argument_preserves_translation_metres():
    X = np.eye(4)
    X[:3, 3] = [-0.065, 0.007, 0.058]

    argument = solver.initial_to_argument(X)
    values = np.array([float(v) for v in argument.split(",")])

    assert np.allclose(values[:3], [-0.065, 0.007, 0.058])


def test_command_passes_options_without_explicit_initial():
    command = solver.build_command(
        dataset_dir="dataset",
        initial=None,
        mode="wrist",
        trim=0.8,
        max_distance_m=0.15,
        binary="calibrate",
    )

    assert command[0] == "calibrate"
    assert command[1] == "dataset"
    assert command[2] == "wrist"
    assert command[-2] == "0.8"
    assert command[-1] == "0.15"

    initial_values = [float(v) for v in command[3].split(",")]
    assert np.allclose(initial_values, np.zeros(6))


def test_command_passes_options_with_initial():
    X = geometry.make_T(np.eye(3), [0.5, 0.25, 0.125])
    command = solver.build_command(
        dataset_dir="dataset",
        initial=X,
        mode="fixed",
        trim=0.7,
        max_distance_m=0.2,
        binary="calibrate",
    )

    values = [float(v) for v in command[3].split(",")]
    assert np.allclose(values[:3], [0.5, 0.25, 0.125])
    assert command[2] == "fixed"
    assert command[-2] == "0.7"
    assert command[-1] == "0.2"


def test_command_rejects_unknown_mode():
    with pytest.raises(ValueError):
        solver.build_command(
            dataset_dir="dataset",
            initial=None,
            mode="other",
            trim=0.8,
            max_distance_m=0.15,
            binary="calibrate",
        )


def _install_fake_run(monkeypatch, tmp_path, captured):
    fake = tmp_path / "calibrate"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")

    class Result:
        returncode = 0
        stdout = "0,0,0,0\n0,0,0,0\n0,0,0,0\n0,0,0,0\n"
        stderr = "ee_from_camera rmse_m=0.001 matches=10 condition=1 iterations=2\n"

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return Result()

    monkeypatch.setattr(solver.subprocess, "run", fake_run)
    return fake


def test_trim_and_distance_are_passed_without_initial(tmp_path, monkeypatch):
    captured = {}
    fake = _install_fake_run(monkeypatch, tmp_path, captured)
    solver.run(str(tmp_path), None, trim=0.8, max_distance_m=0.15, binary=str(fake))
    cmd = captured["cmd"]
    assert [float(x) for x in cmd[3].split(",")] == pytest.approx([0.0] * 6, abs=1e-12)
    assert float(cmd[4]) == pytest.approx(0.8)
    assert float(cmd[5]) == pytest.approx(0.15)


def test_initial_is_passed_when_given(tmp_path, monkeypatch):
    captured = {}
    fake = _install_fake_run(monkeypatch, tmp_path, captured)
    X = geometry.make_T(np.eye(3), [0.5, 0.25, 0.125])
    solver.run(str(tmp_path), X, trim=0.7, max_distance_m=0.2, binary=str(fake))
    cmd = captured["cmd"]
    assert [float(x) for x in cmd[3].split(",")][:3] == pytest.approx(
        [0.5, 0.25, 0.125], abs=1e-12
    )
    assert float(cmd[4]) == pytest.approx(0.7)
    assert float(cmd[5]) == pytest.approx(0.2)
