"""前処理 + ElasticNet 回帰による物性予測モデル。

* カテゴリ変数: OneHotEncoding
* 数値変数   : 標準化（StandardScaler）
* 交互作用   : 配合比 × 物性値（例: 樹脂比率 × 軟化点）と、配合比の2乗項（最適点の表現用）
* 目的変数   : 剥離強度はそのまま、粘度は log10 変換して学習（桁で効く物性のため）

数値列はすべて標準化しているので、回帰係数は「1標準偏差あたりの寄与」＝標準化回帰係数
として比較できる。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import spec

# 配合比 × 物性値 の交互作用（新しい列名: (配合比列, 物性列)）
INTERACTIONS: dict[str, tuple[str, str]] = {
    "polymer_pct×styrene_pct": ("polymer_pct", "styrene_pct"),
    "polymer_pct×diblock_pct": ("polymer_pct", "diblock_pct"),
    "resin_pct×softening_point": ("resin_pct", "softening_point"),
    "oil_pct×oil_viscosity": ("oil_pct", "oil_viscosity"),
}
# 非線形（最適点）を線形モデルで表すための2乗項
SQUARES: list[str] = ["polymer_pct", "resin_pct", "oil_pct", "diblock_pct"]

ENGINEERED_COLS: list[str] = list(INTERACTIONS) + [f"{c}^2" for c in SQUARES]
MODEL_NUMERIC_COLS: list[str] = spec.NUMERIC_COLS + ENGINEERED_COLS


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """交互作用項・2乗項を追加する（Pipeline 内の FunctionTransformer から呼ばれる）。"""
    X = X[spec.FEATURE_COLS].copy()
    for name, (a, b) in INTERACTIONS.items():
        X[name] = X[a].astype(float) * X[b].astype(float)
    for c in SQUARES:
        X[f"{c}^2"] = X[c].astype(float) ** 2
    return X


def feature_label(name: str) -> str:
    """モデル内部の特徴量名を日本語の表示名に変換する。"""
    short = {
        "polymer_pct": "ポリマー比率",
        "resin_pct": "樹脂比率",
        "oil_pct": "オイル比率",
        "additive_pct": "添加物比率",
        "styrene_pct": "スチレン比",
        "diblock_pct": "ジブロック量",
        "softening_point": "軟化点",
        "oil_viscosity": "オイル動粘度",
    }
    if name.startswith("num__"):
        body = name[5:]
        if body.endswith("^2"):
            return f"{short[body[:-2]]}²"
        return "×".join(short[p] for p in body.split("×"))
    if name.startswith("cat__"):
        body = name[5:]
        for col in spec.CATEGORY_COLS:
            if body.startswith(col + "_"):
                return f"{spec.LABELS[col]}={body[len(col) + 1:]}"
    return name


def build_pipeline(random_state: int = 0) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(
                    categories=[spec.CATEGORY_LEVELS[c] for c in spec.CATEGORY_COLS],
                    handle_unknown="ignore",
                ),
                spec.CATEGORY_COLS,
            ),
            ("num", StandardScaler(), MODEL_NUMERIC_COLS),
        ]
    )
    reg = ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
        alphas=50,
        cv=5,
        max_iter=50_000,
        random_state=random_state,
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(add_engineered_features)),
            ("pre", pre),
            ("reg", reg),
        ]
    )


@dataclass
class PropertyModel:
    """1つの物性を予測するモデル（学習済み Pipeline と CV 結果を保持）。"""

    target: str
    log_target: bool
    clip: tuple[float, float]
    pipeline: Pipeline
    cv_pred: np.ndarray
    cv_metrics: dict[str, float] = field(default_factory=dict)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        y = self.pipeline.predict(X[spec.FEATURE_COLS])
        if self.log_target:
            y = 10.0**y
        return np.clip(y, *self.clip)

    def coefficients(self) -> pd.DataFrame:
        """標準化回帰係数（カテゴリはダミー変数の係数）を |係数| 降順で返す。"""
        names = self.pipeline.named_steps["pre"].get_feature_names_out()
        coef = self.pipeline.named_steps["reg"].coef_
        df = pd.DataFrame(
            {
                "feature": names,
                "label": [feature_label(n) for n in names],
                "kind": ["カテゴリ" if n.startswith("cat__") else "数値" for n in names],
                "coef": coef,
            }
        )
        df["abs_coef"] = df["coef"].abs()
        return df.sort_values("abs_coef", ascending=False).reset_index(drop=True)

    @property
    def alpha(self) -> float:
        return float(self.pipeline.named_steps["reg"].alpha_)

    @property
    def l1_ratio(self) -> float:
        return float(self.pipeline.named_steps["reg"].l1_ratio_)


def _fit_property(
    df: pd.DataFrame, target: str, log_target: bool, clip, n_splits: int, random_state: int
) -> PropertyModel:
    X = df[spec.FEATURE_COLS]
    y_raw = df[target].to_numpy(dtype=float)
    y = np.log10(y_raw) if log_target else y_raw

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_pred = cross_val_predict(build_pipeline(random_state), X, y, cv=kf)
    if log_target:
        cv_pred = 10.0**cv_pred
    cv_pred = np.clip(cv_pred, *clip)

    metrics = {
        "R2": float(r2_score(y_raw, cv_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_raw, cv_pred))),
    }
    pipe = build_pipeline(random_state).fit(X, y)
    return PropertyModel(target, log_target, clip, pipe, cv_pred, metrics)


@dataclass
class FormulationModels:
    """剥離強度・粘度の2モデルをまとめたもの。"""

    peel: PropertyModel
    viscosity: PropertyModel

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "pred_peel": self.peel.predict(X),
                "pred_viscosity": self.viscosity.predict(X),
            },
            index=X.index,
        )

    def metrics_table(self) -> pd.DataFrame:
        rows = []
        for name, m, unit in [
            ("剥離強度", self.peel, "N"),
            ("粘度", self.viscosity, "mPa・s"),
        ]:
            rows.append(
                {
                    "目的変数": name,
                    "CV R2": round(m.cv_metrics["R2"], 3),
                    "CV RMSE": round(m.cv_metrics["RMSE"], 2 if unit == "N" else 0),
                    "単位": unit,
                    "学習スケール": "log10" if m.log_target else "そのまま",
                    "alpha": round(m.alpha, 5),
                    "l1_ratio": m.l1_ratio,
                }
            )
        return pd.DataFrame(rows)


def train_models(df: pd.DataFrame, n_splits: int = 5, random_state: int = 0) -> FormulationModels:
    """データセットから剥離強度・粘度の ElasticNet モデルを学習し、CV 評価も行う。"""
    peel = _fit_property(df, spec.TARGET_PEEL, False, spec.PEEL_RANGE, n_splits, random_state)
    visc = _fit_property(df, spec.TARGET_VISC, True, spec.VISC_RANGE, n_splits, random_state)
    return FormulationModels(peel=peel, viscosity=visc)
