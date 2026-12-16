"""留一帧重解脚本测试（monkeypatch 掉真实求解）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "apps"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from handeye import armgs_io, cloud  # noqa: E402
import validate_loo  # noqa: E402


def make_dataset(root: Path, n: int = 4) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(n):
        lines.append(f"0 0 0 {i * 10} 0 300")
        pts = np.array([[0.1 + 0.002 * j, 0.2, 0.5] for j in range(8)])
        cloud.write_pcd(str(root / f"view{i + 1}.pcd"), pts)
    (root / "RobotPoses.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_run_loo_compares_subsets(tmp_path, monkeypatch):
    source = make_dataset(tmp_path / "src")
    work = tmp_path / "loo"
    calls = []

    def fake_run(dataset_dir, initial=None, mode="wrist", trim=0.8,
                 max_distance_m=0.15, binary=None, timeout_s=1800):
        calls.append(dataset_dir)
        X = np.eye(4)
        X[0, 3] = 0.1 if dataset_dir == str(source) else 0.102
        return {"matrix": X, "rmse_m": 0.001, "matches": 10, "condition": 5.0,
                "iterations": 2}

    monkeypatch.setattr(validate_loo.solver, "run", fake_run)

    result = validate_loo.run_loo(str(source), np.eye(4), str(work), limit=2)

    assert len(calls) == 3                    # 全量 + 两次留一
    assert len(result["rows"]) == 2
    assert [r["removed"] for r in result["rows"]] == [1, 2]
    for row in result["rows"]:
        assert row["ok"]
        assert row["translation_mm"] == pytest.approx(2.0, abs=1e-9)
        assert row["rotation_deg"] == pytest.approx(0.0, abs=1e-9)
    assert len(armgs_io.load_views(str(source))) == 4
    assert len(armgs_io.load_views(str(work / "without_01"))) == 3
    assert (work / "without_01" / "RobotPoses.dat").read_text().count("\n") == 3


def test_run_loo_records_failure(tmp_path, monkeypatch):
    source = make_dataset(tmp_path / "src")
    work = tmp_path / "loo"

    def fake_run(dataset_dir, initial=None, mode="wrist", trim=0.8,
                 max_distance_m=0.15, binary=None, timeout_s=1800):
        if dataset_dir != str(source) and "without_01" in dataset_dir:
            raise RuntimeError("insufficient overlap")
        X = np.eye(4)
        return {"matrix": X, "rmse_m": 0.001, "matches": 10, "condition": 5.0,
                "iterations": 2}

    monkeypatch.setattr(validate_loo.solver, "run", fake_run)

    result = validate_loo.run_loo(str(source), np.eye(4), str(work), limit=2)

    assert result["rows"][0]["ok"] is False
    assert "insufficient overlap" in result["rows"][0]["error"]
    assert result["rows"][1]["ok"] is True
