"""架空の配合・評価データを生成するモジュール。

ホットメルト系粘着剤を想定した *一般的な* 物理傾向だけを手作りの関数で再現した
ダミーデータです。係数はすべて説明用に作った値で、実在の処方・実験データとは
一切関係ありません。

再現している傾向（定性的）
--------------------------
剥離強度
  * 樹脂（粘着付与剤）比率には最適値があり、多すぎても少なすぎても低下する
  * ジブロック量はタックを上げるが、多すぎると凝集力が落ちて低下する
  * オイルが多いと凝集力が下がり低下する
  * 樹脂軟化点の効果は樹脂比率が高いほど大きい（交互作用）
  * ポリマー種類 × 樹脂種類の相溶性（例: SEBS と水添脂環族は相性が良い）
溶融粘度（対数スケールで加法的）
  * ポリマー比率・スチレン比・樹脂軟化点で上昇、オイル比率・ジブロック量で低下
  * オイル動粘度の効果はオイル比率が高いほど大きい（交互作用）
  * ポリマー比率 × スチレン比の交互作用
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import spec

# カテゴリごとの効果（架空値）
_PEEL_POLYMER = {"SIS": 0.8, "SBS": 0.0, "SEBS": -0.6}
_PEEL_RESIN = {"C5系": 0.0, "C9系": -0.3, "ロジンエステル": 0.5, "水添脂環族": 0.2}
_PEEL_OIL = {"パラフィン系": 0.0, "ナフテン系": 0.2}
_PEEL_ADDITIVE = {"酸化防止剤A": 0.0, "酸化防止剤B": 0.05, "UV吸収剤": -0.15}
_PEEL_COMPAT = {  # ポリマー × 樹脂 の相溶性
    ("SEBS", "水添脂環族"): 0.9,
    ("SEBS", "C9系"): -0.7,
    ("SIS", "C5系"): 0.4,
    ("SBS", "ロジンエステル"): 0.3,
}

_LOGV_POLYMER = {"SIS": 0.0, "SBS": 0.05, "SEBS": 0.13}
_LOGV_RESIN = {"C5系": 0.0, "C9系": 0.03, "ロジンエステル": -0.05, "水添脂環族": 0.02}
_LOGV_OIL = {"パラフィン系": 0.0, "ナフテン系": -0.03}


def _check_bounds(bounds: dict[str, tuple[float, float]]) -> None:
    for col, (lo, hi) in bounds.items():
        if lo > hi:
            raise ValueError(f"{col} の下限 ({lo}) が上限 ({hi}) を超えています")
    lo_sum = sum(bounds[c][0] for c in spec.RATIO_COLS)
    hi_sum = sum(bounds[c][1] for c in spec.RATIO_COLS)
    if not (lo_sum <= 100.0 <= hi_sum):
        raise ValueError(
            f"配合比率の上下限では合計100%を作れません（下限合計 {lo_sum:.1f}%, 上限合計 {hi_sum:.1f}%）"
        )


def sample_compositions(
    n: int,
    rng: np.random.Generator,
    bounds: dict[str, tuple[float, float]] | None = None,
    max_rounds: int = 200,
) -> pd.DataFrame:
    """4成分の配合比率（0.1%刻み、合計ちょうど100%）を一様に近い形でサンプリングする。

    ポリマー・樹脂・添加物を上下限内で抽選し、オイル = 100 − 他3成分 とした上で
    オイルの上下限を満たすものだけを採用する（棄却サンプリング）。
    """
    bounds = {**spec.BOUNDS, **(bounds or {})}
    _check_bounds(bounds)

    def tenths(col: str, m: int) -> np.ndarray:
        lo, hi = bounds[col]
        return rng.integers(round(lo * 10), round(hi * 10) + 1, size=m)

    o_lo, o_hi = (round(v * 10) for v in bounds["oil_pct"])
    chunks: list[np.ndarray] = []
    got = 0
    for _ in range(max_rounds):
        m = max(4 * (n - got), 2000)
        p, r, a = tenths("polymer_pct", m), tenths("resin_pct", m), tenths("additive_pct", m)
        o = 1000 - p - r - a  # 整数（0.1%単位）で計算するので合計は厳密に100%
        ok = (o >= o_lo) & (o <= o_hi)
        if ok.any():
            chunks.append(np.column_stack([p[ok], r[ok], o[ok], a[ok]]))
            got += int(ok.sum())
        if got >= n:
            break
    if got == 0:
        raise ValueError("指定された上下限では合計100%の配合が見つかりませんでした")
    arr = np.vstack(chunks)[:n] / 10.0
    return pd.DataFrame(arr, columns=spec.RATIO_COLS)


def sample_formulations(
    n: int,
    rng: np.random.Generator,
    bounds: dict[str, tuple[float, float]] | None = None,
    fixed: dict[str, str | None] | None = None,
) -> pd.DataFrame:
    """配合比率・物性値・カテゴリをまとめてサンプリングする（逆解析の候補生成にも使用）。"""
    bounds = {**spec.BOUNDS, **(bounds or {})}
    fixed = {k: v for k, v in (fixed or {}).items() if v}
    df = sample_compositions(n, rng, bounds)
    m = len(df)
    for col, levels in spec.CATEGORY_LEVELS.items():
        if col in fixed:
            if fixed[col] not in levels:
                raise ValueError(f"{col} の値 {fixed[col]!r} は {levels} のいずれかである必要があります")
            df[col] = fixed[col]
        else:
            df[col] = rng.choice(levels, size=m)
    for col in spec.PROPERTY_COLS:
        lo, hi = bounds[col]
        step = 1.0 if col != "oil_viscosity" else 5.0
        df[col] = np.round(rng.uniform(lo, hi, size=m) / step) * step
        df[col] = df[col].clip(lo, hi)
    return df[spec.FEATURE_COLS]


def true_peel(df: pd.DataFrame) -> np.ndarray:
    """ノイズなしの「真の」剥離強度 [N]（デモ用の架空関数）。"""
    P, R, O = df["polymer_pct"], df["resin_pct"], df["oil_pct"]
    S, D, SP, V = df["styrene_pct"], df["diblock_pct"], df["softening_point"], df["oil_viscosity"]
    y = (
        2.3
        + 5.0 * np.exp(-(((R - 46.0) / 14.0) ** 2))  # 樹脂比率の最適点
        + 0.03 * (P - 30) - 0.002 * (P - 30) ** 2  # ポリマー（凝集力）
        + 0.045 * D - 0.0008 * D**2  # ジブロック（タック ↔ 凝集力）
        - 0.03 * (S - 25)  # スチレン比↑で硬くなる
        + 0.016 * (SP - 110) * (R / 40.0)  # 軟化点 × 樹脂比率
        - 0.0018 * O**2  # オイル過多で凝集力低下
        + 0.002 * (V - 200) * (O / 40.0)  # 高粘度オイルはやや有利
        + df["polymer_type"].map(_PEEL_POLYMER)
        + df["resin_type"].map(_PEEL_RESIN)
        + df["oil_type"].map(_PEEL_OIL)
        + df["additive_type"].map(_PEEL_ADDITIVE)
        + [_PEEL_COMPAT.get((p, r), 0.0) for p, r in zip(df["polymer_type"], df["resin_type"])]
    )
    return np.asarray(y, dtype=float)


def true_log10_viscosity(df: pd.DataFrame) -> np.ndarray:
    """ノイズなしの「真の」log10(溶融粘度 [mPa・s])（デモ用の架空関数）。"""
    P, O = df["polymer_pct"], df["oil_pct"]
    S, D, SP, V = df["styrene_pct"], df["diblock_pct"], df["softening_point"], df["oil_viscosity"]
    y = (
        3.55
        + 0.014 * (P - 30)
        + 0.005 * (S - 25)
        + 0.0003 * (P - 30) * (S - 25)  # ポリマー比率 × スチレン比
        - 0.004 * (D - 30)
        + 0.004 * (SP - 110)
        - 0.012 * (O - 20)
        + 0.0005 * (V - 200) * (O / 20.0)  # オイル比率 × 動粘度
        + df["polymer_type"].map(_LOGV_POLYMER)
        + df["resin_type"].map(_LOGV_RESIN)
        + df["oil_type"].map(_LOGV_OIL)
    )
    return np.asarray(y, dtype=float)


def generate_dataset(n_samples: int = 300, seed: int = 42) -> pd.DataFrame:
    """架空の配合・評価データセットを生成する。

    Returns
    -------
    DataFrame
        spec.FEATURE_COLS + [peel_strength, viscosity] の列を持つ。
    """
    rng = np.random.default_rng(seed)
    df = sample_formulations(n_samples, rng)
    peel = true_peel(df) + rng.normal(0.0, 0.35, size=len(df))
    logv = true_log10_viscosity(df) + rng.normal(0.0, 0.035, size=len(df))
    df[spec.TARGET_PEEL] = np.round(np.clip(peel, *spec.PEEL_RANGE), 2)
    df[spec.TARGET_VISC] = np.round(np.clip(10.0**logv, *spec.VISC_RANGE), -1)
    df.insert(0, "sample_id", [f"F{i + 1:04d}" for i in range(len(df))])
    return df.reset_index(drop=True)


if __name__ == "__main__":
    data = generate_dataset()
    print(data.head())
    print(data[[spec.TARGET_PEEL, spec.TARGET_VISC]].describe())
