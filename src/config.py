"""config.yaml の読み込み。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG: dict[str, Any] = {
    "data": {"n_samples": 300, "seed": 42},
    "model": {"cv_folds": 5, "seed": 0},
    "inverse_design": {"n_candidates": 20000, "top_n": 10, "seed": 0},
}


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """設定を読み込み、未指定の項目はデフォルト値で補う。"""
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    loaded: dict[str, Any] = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {sec: {**vals, **(loaded.get(sec) or {})} for sec, vals in DEFAULT_CONFIG.items()}
