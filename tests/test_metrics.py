"""metrics.transform_difference 测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from handeye import geometry, metrics  # noqa: E402


def test_transform_difference_identity():
    X = geometry.make_T(np.eye(3), [0.1, 0.2, 0.3])
    d = metrics.transform_difference(X, X)
    assert d["translation_mm"] == pytest.approx(0.0, abs=1e-9)
    assert d["rotation_deg"] == pytest.approx(0.0, abs=1e-9)


def test_transform_difference_translation():
    ref = np.eye(4)
    est = geometry.make_T(np.eye(3), [0.01, 0.0, 0.0])
    d = metrics.transform_difference(ref, est)
    assert d["translation_mm"] == pytest.approx(10.0, abs=1e-9)
    assert d["rotation_deg"] == pytest.approx(0.0, abs=1e-9)


def test_transform_difference_rotation():
    ref = np.eye(4)
    c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    est = geometry.make_T(Rz, [0.0, 0.0, 0.0])
    d = metrics.transform_difference(ref, est)
    assert d["translation_mm"] == pytest.approx(0.0, abs=1e-9)
    assert d["rotation_deg"] == pytest.approx(90.0, abs=1e-6)
