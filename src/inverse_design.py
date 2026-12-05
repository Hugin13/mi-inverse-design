"""目標物性に近い配合を探索する逆解析モジュール。

手順
----
1. 制約（配合比率の合計100%・各パラメータの上下限・カテゴリ固定）を満たす候補配合を
   ランダムに大量生成する（`synthetic_data.sample_formulations` を流用）
2. 学習済みモデルで全候補の剥離強度・粘度を予測する
3. 目標値との「重み付き正規化距離」でスコア付けし、上位 N 件を返す

    score = sqrt( w_p * ((peel - peel*) / 10)^2 + w_v * ((visc - visc*) / 9000)^2 ),  w_p + w_v = 1

（各物性を取り得るレンジ幅で割って無次元化しているので、単位の違いに引きずられない）

あわせて、全候補の中で「剥離強度が高く・粘度が低い」方向のパレートフロントも判定する。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import spec
from .model import FormulationModels
from .synthetic_data import sample_formulations


@dataclass
class DesignConstraints:
    """探索条件。bounds は spec.BOUNDS の部分集合を上書きする。fixed は None/空文字なら自由。"""

    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    fixed: dict[str, str | None] = field(default_factory=dict)

    def resolved_bounds(self) -> dict[str, tuple[float, float]]:
        out = dict(spec.BOUNDS)
        for col, (lo, hi) in self.bounds.items():
            if col not in spec.BOUNDS:
                raise KeyError(f"未知のパラメータ: {col}")
            s_lo, s_hi = spec.BOUNDS[col]
            lo, hi = float(lo), float(hi)
            if lo < s_lo or hi > s_hi:
                raise ValueError(f"{col} の範囲 {lo}–{hi} が仕様範囲 {s_lo}–{s_hi} を外れています")
            out[col] = (lo, hi)
        return out

    def resolved_fixed(self) -> dict[str, str]:
        return {k: v for k, v in self.fixed.items() if v}


@dataclass
class InverseDesignResult:
    candidates: pd.DataFrame  # 全候補（予測値・スコア・パレートフラグ付き）
    top: pd.DataFrame  # 上位 N 件
    target_peel: float
    target_viscosity: float


def pareto_mask(peel: np.ndarray, visc: np.ndarray) -> np.ndarray:
    """剥離強度は大きいほど良い・粘度は小さいほど良い、とした非劣解の判定。"""
    order = np.lexsort((-peel, visc))  # 粘度昇順（同値なら剥離強度降順）
    mask = np.zeros(len(peel), dtype=bool)
    best = -np.inf
    for i in order:
        if peel[i] > best:
            mask[i] = True
            best = peel[i]
    return mask


def run_inverse_design(
    models: FormulationModels,
    target_peel: float,
    target_viscosity: float,
    weight_peel: float = 1.0,
    weight_viscosity: float = 1.0,
    constraints: DesignConstraints | None = None,
    n_candidates: int = 20_000,
    top_n: int = 10,
    seed: int = 0,
) -> InverseDesignResult:
    if not (spec.PEEL_RANGE[0] <= target_peel <= spec.PEEL_RANGE[1]):
        raise ValueError(f"目標剥離強度は {spec.PEEL_RANGE} の範囲で指定してください")
    if not (spec.VISC_RANGE[0] <= target_viscosity <= spec.VISC_RANGE[1]):
        raise ValueError(f"目標粘度は {spec.VISC_RANGE} の範囲で指定してください")
    if weight_peel < 0 or weight_viscosity < 0 or weight_peel + weight_viscosity == 0:
        raise ValueError("重みは0以上で、少なくとも一方は正の値にしてください")

    constraints = constraints or DesignConstraints()
    rng = np.random.default_rng(seed)
    cand = sample_formulations(
        n_candidates,
        rng,
        bounds=constraints.resolved_bounds(),
        fixed=constraints.resolved_fixed(),
    )
    cand = cand.drop_duplicates().reset_index(drop=True)
    cand = pd.concat([cand, models.predict(cand)], axis=1)

    w_sum = weight_peel + weight_viscosity
    wp, wv = weight_peel / w_sum, weight_viscosity / w_sum
    peel_span = spec.PEEL_RANGE[1] - spec.PEEL_RANGE[0]
    visc_span = spec.VISC_RANGE[1] - spec.VISC_RANGE[0]
    cand["score"] = np.sqrt(
        wp * ((cand["pred_peel"] - target_peel) / peel_span) ** 2
        + wv * ((cand["pred_viscosity"] - target_viscosity) / visc_span) ** 2
    )
    cand["total_pct"] = cand[spec.RATIO_COLS].sum(axis=1).round(6)
    cand["pareto"] = pareto_mask(cand["pred_peel"].to_numpy(), cand["pred_viscosity"].to_numpy())

    top = cand.nsmallest(top_n, "score").reset_index(drop=True)
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    return InverseDesignResult(cand, top, float(target_peel), float(target_viscosity))
