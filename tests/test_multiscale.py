"""体素降采样、多尺度金字塔与数据集重写测试（不需要二进制）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "apps"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from handeye import armgs_io, cloud, solver  # noqa: E402


def make_dataset(root: Path, n: int = 4) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(n):
        lines.append(f"0 0 0 {i * 10} 0 300")
        pts = np.array([[0.1 + 0.002 * j, 0.2, 0.5] for j in range(8)])
        cloud.write_pcd(str(root / f"view{i + 1}.pcd"), pts)
    (root / "RobotPoses.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_voxel_downsample_centroid():
    points = np.array([
        [0.001, 0.001, 0.001],
        [0.002, 0.002, 0.002],
        [0.101, 0.001, 0.001],
    ])
    out = cloud.voxel_downsample(points, 0.01)
    assert out.shape == (2, 3)
    first = out[np.argmin(out[:, 0])]
    assert np.allclose(first, [0.0015, 0.0015, 0.0015])


def test_voxel_downsample_filters_nonfinite_and_empty():
    out = cloud.voxel_downsample(np.empty((0, 3)), 0.01)
    assert out.shape == (0, 3)

    points = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [0.0, np.inf, 0.0]])
    out = cloud.voxel_downsample(points, 0.01)
    assert out.shape == (1, 3)


def test_voxel_downsample_rejects_bad_input():
    with pytest.raises(ValueError):
        cloud.voxel_downsample(np.zeros((4, 2)), 0.01)
    with pytest.raises(ValueError):
        cloud.voxel_downsample(np.zeros((4, 3)), 0.0)


def test_write_downsampled_dataset(tmp_path):
    source = make_dataset(tmp_path / "src")
    output = tmp_path / "out"

    armgs_io.write_downsampled_dataset(str(source), str(output), 0.01)

    assert (output / "RobotPoses.dat").read_text() == \
        (source / "RobotPoses.dat").read_text()
    views = armgs_io.load_views(str(output))
    assert len(views) == 4
    for view in views:
        assert len(view) <= 8
    assert armgs_io.load_views(str(source))[0].shape == (8, 3)


def test_run_multiscale_propagates_initial_and_options(tmp_path, monkeypatch):
    source = make_dataset(tmp_path / "src")
    calls = []

    def fake_run(dataset_dir, initial=None, mode="wrist", trim=0.8,
                 max_distance_m=0.15, binary=None, timeout_s=1800):
        calls.append({"dataset_dir": dataset_dir, "initial": np.asarray(initial).copy(),
                      "trim": trim, "max_distance_m": max_distance_m})
        X = np.asarray(initial, dtype=float).copy()
        X[0, 3] += 0.001
        return {"matrix": X, "rmse_m": 0.001, "matches": 10, "condition": 5.0,
                "iterations": 2}

    monkeypatch.setattr(solver, "run", fake_run)
    X0 = np.eye(4)

    result = solver.run_multiscale(str(source), str(tmp_path / "work"), X0)

    assert len(calls) == 3
    assert [c["trim"] for c in calls] == [0.70, 0.70, 0.70]
    assert [c["max_distance_m"] for c in calls] == [0.080, 0.040, 0.020]

    expected0 = X0
    expected1 = X0.copy()
    expected1[0, 3] += 0.001
    expected2 = X0.copy()
    expected2[0, 3] += 0.002

    assert np.allclose(calls[0]["initial"], expected0)
    assert np.allclose(calls[1]["initial"], expected1)
    assert np.allclose(calls[2]["initial"], expected2)
    assert (tmp_path / "work" / "coarse").is_dir()
    assert (tmp_path / "work" / "fine").is_dir()
    assert [s["name"] for s in result["stages"]] == ["coarse", "medium", "fine"]
    assert np.allclose(result["matrix"], result["stages"][-1]["matrix"])
    assert result["rmse_m"] == 0.001


def test_run_multiscale_rejects_empty_levels(tmp_path):
    with pytest.raises(ValueError):
        solver.run_multiscale(str(tmp_path), str(tmp_path / "w"), np.eye(4), levels=())
