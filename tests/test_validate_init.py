"""初值敏感性脚本测试（monkeypatch 求解器）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "apps"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import validate_init  # noqa: E402


def test_run_init_sensitivity_builds_five_cases(tmp_path, monkeypatch):
    seen = []

    def fake_multiscale(dataset_dir, work_dir, initial, binary=None):
        seen.append(np.asarray(initial).copy())
        X = np.asarray(initial).copy()
        X[0, 3] += 0.001 * len(seen)
        return {"matrix": X, "rmse_m": 0.001, "iterations": 2}

    monkeypatch.setattr(validate_init.solver, "run_multiscale", fake_multiscale)
    x0 = np.eye(4)

    result = validate_init.run_init_sensitivity(
        str(tmp_path / "dataset"), x0, str(tmp_path / "work"))

    assert [r["name"] for r in result["rows"]] == [
        "base", "+translation", "-translation", "+rotation", "-rotation"]
    assert all(r["ok"] for r in result["rows"])
    assert len(seen) == 5
    assert np.allclose(seen[0], x0)
    assert result["rows"][0]["translation_mm"] == 0.0
    assert result["rows"][0]["rotation_deg"] == 0.0
    # 平移方向相反，扰动大小相同
    assert np.allclose(seen[1][:3, 3] - x0[:3, 3],
                       -(seen[2][:3, 3] - x0[:3, 3]))
    assert abs(np.linalg.norm(seen[1][:3, 3] - x0[:3, 3]) - 0.02) < 1e-12
