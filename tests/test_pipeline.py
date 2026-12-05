"""データ生成 → 学習 → 逆解析 → アプリ実行 までの簡易検証。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import spec
from src.config import load_config
from src.inverse_design import DesignConstraints, pareto_mask, run_inverse_design
from src.model import train_models
from src.synthetic_data import generate_dataset, sample_compositions

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return generate_dataset(300, seed=42)


@pytest.fixture(scope="module")
def models(data):
    return train_models(data)


def test_config_loads():
    cfg = load_config()
    assert cfg["data"]["n_samples"] == 300
    assert cfg["inverse_design"]["top_n"] == 10


def test_dataset_respects_spec(data):
    assert len(data) == 300
    assert np.allclose(data[spec.RATIO_COLS].sum(axis=1), 100.0)
    for col, (lo, hi) in spec.BOUNDS.items():
        assert data[col].between(lo, hi).all(), col
    for col, levels in spec.CATEGORY_LEVELS.items():
        assert set(data[col]) <= set(levels), col
    assert data[spec.TARGET_PEEL].between(*spec.PEEL_RANGE).all()
    assert data[spec.TARGET_VISC].between(*spec.VISC_RANGE).all()


def test_dataset_is_reproducible():
    pd.testing.assert_frame_equal(generate_dataset(50, seed=1), generate_dataset(50, seed=1))


def test_infeasible_bounds_raise():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        sample_compositions(10, rng, {"polymer_pct": (10, 11), "resin_pct": (20, 21), "oil_pct": (5, 6)})


def test_models_have_reasonable_cv_scores(models):
    assert models.peel.cv_metrics["R2"] > 0.7
    assert models.viscosity.cv_metrics["R2"] > 0.85
    coef = models.peel.coefficients()
    assert {"feature", "label", "coef"} <= set(coef.columns)
    assert len(models.metrics_table()) == 2


def test_predictions_are_clipped(models, data):
    pred = models.predict(data)
    assert pred["pred_peel"].between(*spec.PEEL_RANGE).all()
    assert pred["pred_viscosity"].between(*spec.VISC_RANGE).all()


def test_inverse_design_constraints(models):
    cons = DesignConstraints(
        bounds={"polymer_pct": (20, 35), "softening_point": (100, 120)},
        fixed={"polymer_type": "SEBS", "resin_type": "水添脂環族", "oil_type": None},
    )
    res = run_inverse_design(models, 6.0, 4000, 1.0, 0.5, cons, n_candidates=5000, top_n=10)
    top = res.top
    assert len(top) == 10
    assert (top["total_pct"] == 100.0).all()
    assert (res.candidates["polymer_type"] == "SEBS").all()
    assert (res.candidates["resin_type"] == "水添脂環族").all()
    assert res.candidates["polymer_pct"].between(20, 35).all()
    assert res.candidates["softening_point"].between(100, 120).all()
    assert top["score"].is_monotonic_increasing
    assert res.candidates["pareto"].any()


def test_inverse_design_hits_reachable_target(models):
    res = run_inverse_design(models, 7.0, 3000, n_candidates=20000)
    best = res.top.iloc[0]
    assert abs(best["pred_peel"] - 7.0) < 0.3
    assert abs(best["pred_viscosity"] - 3000) < 300


def test_inverse_design_rejects_bad_inputs(models):
    with pytest.raises(ValueError):
        run_inverse_design(models, 12.0, 3000)
    with pytest.raises(ValueError):
        run_inverse_design(models, 5.0, 3000, 0.0, 0.0)
    with pytest.raises(ValueError):
        run_inverse_design(models, 5.0, 3000, constraints=DesignConstraints(bounds={"polymer_pct": (5, 30)}))


def test_pareto_mask():
    peel = np.array([5.0, 6.0, 4.0, 7.0])
    visc = np.array([2000, 3000, 2500, 3000])
    assert pareto_mask(peel, visc).tolist() == [True, False, False, True]


def test_app_runs_as_script():
    """marimo ノートブックを通常の Python スクリプトとして全セル実行できること。"""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "app.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
