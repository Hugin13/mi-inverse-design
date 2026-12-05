"""入力変数の仕様（カテゴリ水準・上下限・列名）を一元管理するモジュール。

すべて架空のデモ用定義であり、実在の製品・処方とは無関係です。
"""

from __future__ import annotations

# ---- カテゴリ水準 -------------------------------------------------------
POLYMER_TYPES: list[str] = ["SIS", "SBS", "SEBS"]
RESIN_TYPES: list[str] = ["C5系", "C9系", "ロジンエステル", "水添脂環族"]
OIL_TYPES: list[str] = ["パラフィン系", "ナフテン系"]
ADDITIVE_TYPES: list[str] = ["酸化防止剤A", "酸化防止剤B", "UV吸収剤"]

CATEGORY_LEVELS: dict[str, list[str]] = {
    "polymer_type": POLYMER_TYPES,
    "resin_type": RESIN_TYPES,
    "oil_type": OIL_TYPES,
    "additive_type": ADDITIVE_TYPES,
}

# ---- 配合比率（4成分、合計100%） -----------------------------------------
RATIO_COLS: list[str] = ["polymer_pct", "resin_pct", "oil_pct", "additive_pct"]

# ---- 成分ごとの物性値（数値） --------------------------------------------
PROPERTY_COLS: list[str] = [
    "styrene_pct",
    "diblock_pct",
    "softening_point",
    "oil_viscosity",
]

CATEGORY_COLS: list[str] = list(CATEGORY_LEVELS)
NUMERIC_COLS: list[str] = RATIO_COLS + PROPERTY_COLS
FEATURE_COLS: list[str] = CATEGORY_COLS + NUMERIC_COLS

# 各数値パラメータの仕様上の上下限
BOUNDS: dict[str, tuple[float, float]] = {
    "polymer_pct": (10.0, 50.0),
    "resin_pct": (20.0, 60.0),
    "oil_pct": (5.0, 40.0),
    "additive_pct": (0.5, 5.0),
    "styrene_pct": (10.0, 45.0),
    "diblock_pct": (0.0, 60.0),
    "softening_point": (80.0, 140.0),
    "oil_viscosity": (20.0, 400.0),
}

# ---- 目的変数 -------------------------------------------------------------
TARGET_PEEL = "peel_strength"  # 剥離強度 [N]
TARGET_VISC = "viscosity"  # 溶融粘度 [mPa・s]
PEEL_RANGE: tuple[float, float] = (0.0, 10.0)
VISC_RANGE: tuple[float, float] = (1000.0, 10000.0)

# ---- 表示用ラベル ---------------------------------------------------------
LABELS: dict[str, str] = {
    "polymer_type": "ポリマー種類",
    "resin_type": "樹脂種類",
    "oil_type": "オイル種類",
    "additive_type": "添加物種類",
    "polymer_pct": "ポリマー比率 [%]",
    "resin_pct": "樹脂比率 [%]",
    "oil_pct": "オイル比率 [%]",
    "additive_pct": "添加物比率 [%]",
    "styrene_pct": "スチレン比 [%]",
    "diblock_pct": "ジブロック量 [%]",
    "softening_point": "樹脂軟化点 [℃]",
    "oil_viscosity": "オイル動粘度 [cSt]",
    TARGET_PEEL: "剥離強度 [N]",
    TARGET_VISC: "粘度 [mPa・s]",
}
