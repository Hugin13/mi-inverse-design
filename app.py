import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="MI 配合逆解析デモ（架空データ）")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    _root = Path(mo.notebook_dir() or Path.cwd()).resolve()
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from src import spec
    from src.config import load_config
    from src.inverse_design import DesignConstraints, run_inverse_design
    from src.model import train_models
    from src.synthetic_data import generate_dataset

    return (
        DesignConstraints,
        generate_dataset,
        go,
        load_config,
        make_subplots,
        mo,
        np,
        pd,
        run_inverse_design,
        spec,
        train_models,
    )


@app.cell
def _(mo):
    mo.md("""
    # 🧪 MI 配合逆解析デモ（架空データ）

    ホットメルト粘着剤を想定した **4成分配合（ポリマー / 樹脂 / オイル / 添加物）** について、
    ElasticNet 回帰で **剥離強度** と **溶融粘度** を予測し、目標物性から配合を逆算するデモです。

    > ⚠️ 使用データはすべてプログラムで生成した **架空の合成データ** です。実在の製品・処方・実験結果とは関係ありません。
    """)
    return


@app.cell
def _(generate_dataset, load_config, mo, train_models):
    cfg = load_config()
    with mo.status.spinner(title="架空データを生成し、モデルを学習しています…"):
        data = generate_dataset(cfg["data"]["n_samples"], cfg["data"]["seed"])
        models = train_models(data, cfg["model"]["cv_folds"], cfg["model"]["seed"])
    return cfg, data, models


@app.cell
def _(mo, spec):
    # ---- 順解析タブの入力 UI ----
    f_polymer_type = mo.ui.dropdown(spec.POLYMER_TYPES, value="SIS", label="ポリマー種類")
    f_styrene = mo.ui.number(start=10, stop=45, step=1, value=20, label="スチレン比 [%]")
    f_diblock = mo.ui.number(start=0, stop=60, step=1, value=30, label="ジブロック量 [%]")

    f_resin_type = mo.ui.dropdown(spec.RESIN_TYPES, value="C5系", label="樹脂種類")
    f_softening = mo.ui.number(start=80, stop=140, step=1, value=105, label="軟化点 [℃]")

    f_oil_type = mo.ui.dropdown(spec.OIL_TYPES, value="パラフィン系", label="オイル種類")
    f_oil_visc = mo.ui.number(start=20, stop=400, step=5, value=100, label="動粘度 [cSt]")

    f_add_type = mo.ui.dropdown(spec.ADDITIVE_TYPES, value="酸化防止剤A", label="添加物種類")

    f_polymer_pct = mo.ui.slider(10, 50, step=0.5, value=28, label="ポリマー [%]", show_value=True, full_width=True)
    f_resin_pct = mo.ui.slider(20, 60, step=0.5, value=47, label="樹脂 [%]", show_value=True, full_width=True)
    f_oil_pct = mo.ui.slider(5, 40, step=0.5, value=23, label="オイル [%]", show_value=True, full_width=True)
    f_add_pct = mo.ui.slider(0.5, 5, step=0.1, value=2.0, label="添加物 [%]", show_value=True, full_width=True)
    return (
        f_add_pct,
        f_add_type,
        f_diblock,
        f_oil_pct,
        f_oil_type,
        f_oil_visc,
        f_polymer_pct,
        f_polymer_type,
        f_resin_pct,
        f_resin_type,
        f_softening,
        f_styrene,
    )


@app.cell
def _(
    f_add_pct,
    f_add_type,
    f_diblock,
    f_oil_pct,
    f_oil_type,
    f_oil_visc,
    f_polymer_pct,
    f_polymer_type,
    f_resin_pct,
    f_resin_type,
    f_softening,
    f_styrene,
    mo,
    models,
    pd,
    spec,
):
    # ---- 順解析: 入力 → 正規化 → 予測 ----
    _raw = {
        "polymer_pct": f_polymer_pct.value,
        "resin_pct": f_resin_pct.value,
        "oil_pct": f_oil_pct.value,
        "additive_pct": f_add_pct.value,
    }
    _raw_sum = sum(_raw.values())
    _norm = {k: v / _raw_sum * 100 for k, v in _raw.items()}

    _row = pd.DataFrame(
        [
            {
                "polymer_type": f_polymer_type.value,
                "resin_type": f_resin_type.value,
                "oil_type": f_oil_type.value,
                "additive_type": f_add_type.value,
                **_norm,
                "styrene_pct": f_styrene.value,
                "diblock_pct": f_diblock.value,
                "softening_point": f_softening.value,
                "oil_viscosity": f_oil_visc.value,
            }
        ]
    )
    _pred = models.predict(_row).iloc[0]

    _names = {"polymer_pct": "ポリマー", "resin_pct": "樹脂", "oil_pct": "オイル", "additive_pct": "添加物"}
    _ratio_table = pd.DataFrame(
        {
            "成分": [_names[k] for k in spec.RATIO_COLS] + ["合計"],
            "入力値 [%]": [round(_raw[k], 2) for k in spec.RATIO_COLS] + [round(_raw_sum, 2)],
            "正規化後 [%]": [round(_norm[k], 2) for k in spec.RATIO_COLS] + [100.0],
            "仕様範囲 [%]": [f"{spec.BOUNDS[k][0]:g}–{spec.BOUNDS[k][1]:g}" for k in spec.RATIO_COLS] + ["100"],
        }
    )
    _out_of_range = [
        _names[k] for k in spec.RATIO_COLS if not (spec.BOUNDS[k][0] - 1e-9 <= _norm[k] <= spec.BOUNDS[k][1] + 1e-9)
    ]

    _residual = 100 - _raw_sum
    if abs(_residual) < 0.05:
        _sum_msg = mo.callout(mo.md("入力合計は **100%** です。"), kind="success")
    else:
        _sum_msg = mo.callout(
            mo.md(
                f"入力合計 **{_raw_sum:.1f}%**（残差 {_residual:+.1f}%）。"
                "予測には合計100%に **自動正規化** した比率を使用しています。"
            ),
            kind="warn",
        )
    _range_msg = (
        mo.callout(
            mo.md(f"正規化後の比率が仕様範囲外です: **{'・'.join(_out_of_range)}**（外挿のため予測精度が低下します）"),
            kind="danger",
        )
        if _out_of_range
        else mo.md("")
    )

    _inputs = mo.hstack(
        [
            mo.vstack([mo.md("**① ポリマー**"), f_polymer_type, f_styrene, f_diblock]),
            mo.vstack([mo.md("**② 樹脂**"), f_resin_type, f_softening]),
            mo.vstack([mo.md("**③ オイル**"), f_oil_type, f_oil_visc]),
            mo.vstack([mo.md("**④ 添加物**"), f_add_type]),
        ],
        widths="equal",
        gap=1.5,
    )
    _sliders = mo.vstack([mo.md("**配合比率**"), f_polymer_pct, f_resin_pct, f_oil_pct, f_add_pct])
    _stats = mo.hstack(
        [
            mo.stat(f"{_pred['pred_peel']:.2f} N", label="予測剥離強度（0〜10 N）", bordered=True),
            mo.stat(f"{_pred['pred_viscosity']:,.0f} mPa・s", label="予測粘度（1,000〜10,000 mPa・s）", bordered=True),
        ],
        widths="equal",
    )

    forward_view = mo.vstack(
        [
            mo.md("### 配合条件を入力すると、物性予測がリアルタイムに更新されます"),
            _inputs,
            mo.hstack([_sliders, mo.ui.table(_ratio_table, selection=None, pagination=False)], widths=[1, 1]),
            _sum_msg,
            _range_msg,
            _stats,
        ],
        gap=1.2,
    )
    return (forward_view,)


@app.cell
def _(mo, spec):
    # ---- 逆解析タブの入力 UI（フォーム送信で実行） ----
    _FREE = "指定なし"
    INV_DEFAULTS = {
        "target_peel": 7.0,
        "target_visc": 3000,
        "w_peel": 1.0,
        "w_visc": 1.0,
        "fix_polymer": _FREE,
        "fix_resin": _FREE,
        "fix_oil": _FREE,
        "fix_add": _FREE,
        **{f"rng_{k}": list(v) for k, v in spec.BOUNDS.items()},
    }
    _d = INV_DEFAULTS

    def _range(col, step):
        lo, hi = spec.BOUNDS[col]
        return mo.ui.range_slider(lo, hi, step=step, value=_d[f"rng_{col}"], label=spec.LABELS[col], show_value=True, full_width=True)

    inv_form = (
        mo.md(r"""
        #### 🎯 目標物性と重視度
        {target_peel}
        {w_peel}
        {target_visc}
        {w_visc}

        #### 🔒 カテゴリ固定（任意）
        {fix_polymer} {fix_resin} {fix_oil} {fix_add}

        #### 📏 探索範囲（上下限）
        {rng_polymer_pct}
        {rng_resin_pct}
        {rng_oil_pct}
        {rng_additive_pct}
        {rng_styrene_pct}
        {rng_diblock_pct}
        {rng_softening_point}
        {rng_oil_viscosity}
        """)
        .batch(
            target_peel=mo.ui.slider(0, 10, step=0.1, value=_d["target_peel"], label="目標剥離強度 [N]", show_value=True, full_width=True),
            w_peel=mo.ui.slider(0, 1, step=0.05, value=_d["w_peel"], label="剥離強度の重視度", show_value=True, full_width=True),
            target_visc=mo.ui.slider(1000, 10000, step=100, value=_d["target_visc"], label="目標粘度 [mPa・s]", show_value=True, full_width=True),
            w_visc=mo.ui.slider(0, 1, step=0.05, value=_d["w_visc"], label="粘度の重視度", show_value=True, full_width=True),
            fix_polymer=mo.ui.dropdown([_FREE, *spec.POLYMER_TYPES], value=_FREE, label="ポリマー"),
            fix_resin=mo.ui.dropdown([_FREE, *spec.RESIN_TYPES], value=_FREE, label="樹脂"),
            fix_oil=mo.ui.dropdown([_FREE, *spec.OIL_TYPES], value=_FREE, label="オイル"),
            fix_add=mo.ui.dropdown([_FREE, *spec.ADDITIVE_TYPES], value=_FREE, label="添加物"),
            rng_polymer_pct=_range("polymer_pct", 0.5),
            rng_resin_pct=_range("resin_pct", 0.5),
            rng_oil_pct=_range("oil_pct", 0.5),
            rng_additive_pct=_range("additive_pct", 0.1),
            rng_styrene_pct=_range("styrene_pct", 1),
            rng_diblock_pct=_range("diblock_pct", 1),
            rng_softening_point=_range("softening_point", 1),
            rng_oil_viscosity=_range("oil_viscosity", 5),
        )
        .form(submit_button_label="逆解析を実行", bordered=True)
    )
    return INV_DEFAULTS, inv_form


@app.cell
def _(
    DesignConstraints,
    INV_DEFAULTS,
    cfg,
    go,
    inv_form,
    mo,
    models,
    run_inverse_design,
    spec,
):
    # ---- 逆解析の実行と結果表示 ----
    _p = inv_form.value if inv_form.value is not None else INV_DEFAULTS
    _note = (
        mo.md("_初期条件で実行した結果を表示しています。条件を変えて「逆解析を実行」を押してください。_")
        if inv_form.value is None
        else mo.md("")
    )
    _constraints = DesignConstraints(
        bounds={k: tuple(_p[f"rng_{k}"]) for k in spec.BOUNDS},
        fixed={
            "polymer_type": _p["fix_polymer"],
            "resin_type": _p["fix_resin"],
            "oil_type": _p["fix_oil"],
            "additive_type": _p["fix_add"],
        },
    )
    _constraints.fixed = {k: (None if v == "指定なし" else v) for k, v in _constraints.fixed.items()}

    try:
        _res = run_inverse_design(
            models,
            target_peel=_p["target_peel"],
            target_viscosity=_p["target_visc"],
            weight_peel=_p["w_peel"],
            weight_viscosity=_p["w_visc"],
            constraints=_constraints,
            n_candidates=cfg["inverse_design"]["n_candidates"],
            top_n=cfg["inverse_design"]["top_n"],
            seed=cfg["inverse_design"]["seed"],
        )
        _err = None
    except ValueError as _e:
        _res, _err = None, str(_e)

    if _res is None:
        _result_view = mo.callout(mo.md(f"**探索できませんでした**: {_err}"), kind="danger")
    else:
        _top = _res.top
        _table = _top[
            ["rank", "polymer_type", "styrene_pct", "diblock_pct", "resin_type", "softening_point",
             "oil_type", "oil_viscosity", "additive_type",
             "polymer_pct", "resin_pct", "oil_pct", "additive_pct", "total_pct",
             "pred_peel", "pred_viscosity", "score"]
        ].rename(
            columns={
                "rank": "順位",
                **{c: spec.LABELS[c] for c in spec.FEATURE_COLS},
                "total_pct": "合計 [%]",
                "pred_peel": "予測剥離強度 [N]",
                "pred_viscosity": "予測粘度 [mPa・s]",
                "score": "スコア（小さいほど良い）",
            }
        ).round({"予測剥離強度 [N]": 2, "予測粘度 [mPa・s]": 0, "スコア（小さいほど良い）": 4, "合計 [%]": 1})
        _all_ok = bool((_top["total_pct"].round(6) == 100.0).all())

        _c = _res.candidates
        _front = _c[_c["pareto"]].sort_values("pred_viscosity")
        _fig = go.Figure()
        _fig.add_trace(go.Scattergl(
            x=_c["pred_peel"], y=_c["pred_viscosity"], mode="markers", name=f"探索候補（{len(_c):,}件）",
            marker=dict(size=4, color="#9aa5b1", opacity=0.25), hoverinfo="skip",
        ))
        _fig.add_trace(go.Scatter(
            x=_front["pred_peel"], y=_front["pred_viscosity"], mode="lines+markers", name="パレートフロント（高強度・低粘度）",
            line=dict(color="#2a9d8f", width=2), marker=dict(size=5),
        ))
        _fig.add_trace(go.Scatter(
            x=_top["pred_peel"], y=_top["pred_viscosity"], mode="markers+text", name=f"推奨上位{len(_top)}件",
            text=_top["rank"].astype(str), textposition="top center",
            marker=dict(size=11, color="#e76f51", line=dict(width=1, color="white")),
            customdata=_top[["polymer_type", "resin_type", "polymer_pct", "resin_pct", "oil_pct", "additive_pct"]],
            hovertemplate="#%{text}<br>%{customdata[0]} / %{customdata[1]}<br>"
            "P %{customdata[2]}% / R %{customdata[3]}% / O %{customdata[4]}% / A %{customdata[5]}%"
            "<br>剥離 %{x:.2f} N, 粘度 %{y:,.0f} mPa・s<extra></extra>",
        ))
        _fig.add_trace(go.Scatter(
            x=[_res.target_peel], y=[_res.target_viscosity], mode="markers", name="目標点",
            marker=dict(symbol="star", size=20, color="#f4a261", line=dict(width=1.5, color="black")),
        ))
        _fig.update_layout(
            title="全探索候補の予測物性分布",
            xaxis_title="予測剥離強度 [N]", yaxis_title="予測粘度 [mPa・s]",
            xaxis=dict(range=[0, 10]), yaxis=dict(range=[1000, 10000]),
            height=520, template="plotly_white", legend=dict(orientation="h", y=-0.18),
            margin=dict(l=60, r=20, t=50, b=40),
        )

        _best = _top.iloc[0]
        _result_view = mo.vstack([
            _note,
            mo.hstack([
                mo.stat(f"{len(_c):,}", label="制約を満たす探索候補数", bordered=True),
                mo.stat(f"{_best['pred_peel']:.2f} N", label="1位の予測剥離強度", caption=f"目標 {_res.target_peel:.1f} N", bordered=True),
                mo.stat(f"{_best['pred_viscosity']:,.0f}", label="1位の予測粘度 [mPa・s]", caption=f"目標 {_res.target_viscosity:,.0f}", bordered=True),
            ], widths="equal"),
            mo.md(f"#### 推奨配合 上位{len(_top)}件"),
            mo.callout(
                mo.md("全件で配合比率の合計 = **100.0%** を確認済み ✅" if _all_ok else "⚠️ 合計が100%でない候補があります"),
                kind="success" if _all_ok else "danger",
            ),
            mo.ui.table(_table, selection=None, pagination=False),
            _fig,
        ], gap=1)

    inverse_view = mo.vstack([
        mo.md("### 目標の剥離強度・粘度から、条件を満たす配合を逆算します"),
        mo.md(
            "制約（合計100%・上下限・カテゴリ固定）を満たす候補をランダムに生成して予測し、"
            "目標との重み付き正規化距離が小さい順に並べています。"
        ),
        inv_form,
        _result_view,
    ], gap=1)
    return (inverse_view,)


@app.cell
def _(data, go, make_subplots, mo, models, np, spec):
    # ---- モデル精度・寄与因子分析 ----
    _parity = make_subplots(rows=1, cols=2, subplot_titles=("剥離強度 [N]", "粘度 [mPa・s]"))
    for _i, (_m, _col) in enumerate([(models.peel, spec.TARGET_PEEL), (models.viscosity, spec.TARGET_VISC)], start=1):
        _y = data[_col].to_numpy()
        _lo, _hi = (spec.PEEL_RANGE if _i == 1 else spec.VISC_RANGE)
        _parity.add_trace(go.Scatter(
            x=_y, y=_m.cv_pred, mode="markers", name=spec.LABELS[_col],
            marker=dict(size=6, color="#264653" if _i == 1 else "#e76f51", opacity=0.6),
            hovertemplate="実測 %{x:.2f}<br>予測 %{y:.2f}<extra></extra>", showlegend=False,
        ), row=1, col=_i)
        _parity.add_trace(go.Scatter(
            x=[_lo, _hi], y=[_lo, _hi], mode="lines", line=dict(color="gray", dash="dash"), showlegend=False,
        ), row=1, col=_i)
        _parity.add_annotation(
            text=f"R² = {_m.cv_metrics['R2']:.3f}<br>RMSE = {_m.cv_metrics['RMSE']:.3g}",
            xref=f"x{'' if _i == 1 else _i} domain", yref=f"y{'' if _i == 1 else _i} domain", x=0.03, y=0.97, showarrow=False, align="left",
            bgcolor="rgba(255,255,255,0.8)",
        )
        _parity.update_xaxes(title_text="実測値", row=1, col=_i)
        _parity.update_yaxes(title_text="予測値（交差検証）", row=1, col=_i)
    _parity.update_layout(title="実測 vs 予測（5-fold 交差検証の out-of-fold 予測）", height=430, template="plotly_white")

    def _coef_fig(m, title, n=15):
        _c = m.coefficients()
        _c = _c[_c["abs_coef"] > 0].head(n).iloc[::-1]
        _colors = np.where(_c["coef"] > 0, "#2a9d8f", "#e76f51")
        _f = go.Figure(go.Bar(
            x=_c["coef"], y=_c["label"], orientation="h", marker_color=_colors,
            customdata=_c["kind"], hovertemplate="%{y}<br>係数 %{x:.4f}（%{customdata}）<extra></extra>",
        ))
        _f.update_layout(title=title, height=480, template="plotly_white", xaxis_title="標準化回帰係数",
                         margin=dict(l=180, r=20, t=50, b=40))
        return _f

    _n_zero_p = int((models.peel.coefficients()["coef"] == 0).sum())
    _n_zero_v = int((models.viscosity.coefficients()["coef"] == 0).sum())

    model_view = mo.vstack([
        mo.md("### ElasticNet モデルの精度と、物性に効いている因子"),
        mo.ui.table(models.metrics_table(), selection=None, pagination=False),
        _parity,
        mo.md(
            "#### 標準化回帰係数（|係数| 上位15）\n"
            "数値特徴量は標準化済みなので、係数の大きさ＝1標準偏差変化あたりの寄与として比較できます。"
            "カテゴリはダミー変数の係数です。緑＝正の効果、赤＝負の効果。"
            f"ElasticNet の L1 正則化により、剥離強度で {_n_zero_p} 個・粘度で {_n_zero_v} 個の特徴量が係数0（不要）と判定されています。"
        ),
        mo.hstack([
            _coef_fig(models.peel, "剥離強度への寄与 [N / 1σ]"),
            _coef_fig(models.viscosity, "粘度への寄与 [log10(mPa・s) / 1σ]"),
        ], widths="equal"),
        mo.md("_粘度モデルは log10 スケールで学習しているため、係数 0.1 ≒ 粘度 約1.26倍 を意味します。_"),
        mo.accordion({
            f"学習に使った架空データ（{len(data)}件）を見る": mo.ui.table(data, page_size=10),
        }),
    ], gap=1)
    return (model_view,)


@app.cell
def _(forward_view, inverse_view, mo, model_view):
    mo.ui.tabs(
        {
            "🔬 配合シミュレーター（順解析）": forward_view,
            "🎯 目標物性からの逆解析（Inverse Design）": inverse_view,
            "📊 モデル精度・寄与因子分析": model_view,
        }
    )
    return


if __name__ == "__main__":
    app.run()
