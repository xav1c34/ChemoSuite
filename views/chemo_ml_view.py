"""
views/chemo_ml_view.py — Multimodal Data Fusion, Chemometrics (PLS-DA / OPLS-DA / sPLS-DA / MB-PLS) & Structure Elucidation.
"""

import io
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from views.common import st_df, st_plotly, LOCAL_MODE

_DEMO_DATA_DIR = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo_data"))


def _is_allowed_batch_dir(path: str) -> bool:
    """В веб-режиме сканирование каталогов сервера ограничено папкой demo_data/."""
    if LOCAL_MODE:
        return True
    real = os.path.realpath(path or "")
    try:
        return os.path.commonpath([_DEMO_DATA_DIR, real]) == _DEMO_DATA_DIR
    except ValueError:
        return False

try:
    from modules import chemo_ml
    CHEMO_ML_AVAILABLE = True
except ImportError:
    chemo_ml = None
    CHEMO_ML_AVAILABLE = False

try:
    from modules import batch_screener
    BATCH_SCREENER_AVAILABLE = True
except ImportError:
    batch_screener = None
    BATCH_SCREENER_AVAILABLE = False

try:
    from modules import chemo_pubchem
    CHEMO_PUBCHEM_AVAILABLE = True
except ImportError:
    chemo_pubchem = None
    CHEMO_PUBCHEM_AVAILABLE = False

try:
    from modules import cross_correlation
    CROSS_CORR_AVAILABLE = True
except ImportError:
    cross_correlation = None
    CROSS_CORR_AVAILABLE = False

try:
    from modules import report_generator
    REPORT_GEN_AVAILABLE = True
except ImportError:
    report_generator = None
    REPORT_GEN_AVAILABLE = False

try:
    from modules import multiblock_chemometrics
    MULTIBLOCK_AVAILABLE = True
except ImportError:
    multiblock_chemometrics = None
    MULTIBLOCK_AVAILABLE = False

try:
    from modules import structure_elucidation
    STRUCTURE_ELUCIDATION_AVAILABLE = True
except ImportError:
    structure_elucidation = None
    STRUCTURE_ELUCIDATION_AVAILABLE = False


def _is_finite(v) -> bool:
    try:
        return v is not None and bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def _fmt_pct(v, nd: int = 1) -> str:
    """Форматирует метрику в %; неопределенные значения (None/NaN) -> '—', а не правдоподобное число."""
    return f"{float(v):.{nd}f}%" if _is_finite(v) else "—"


def _split_feature_blocks(X_input: pd.DataFrame) -> "dict":
    """Разбиение матрицы признаков на аналитические блоки (chemo_ml.classify_feature_blocks)."""
    X_num = X_input.apply(pd.to_numeric, errors="coerce")
    X_num = X_num.loc[:, X_num.notna().any(axis=0)]  # полностью нечисловые колонки не используются
    block_map = chemo_ml.classify_feature_blocks(list(X_num.columns))
    blocks = {}
    for col in X_num.columns:
        blocks.setdefault(block_map.get(col, "Other"), []).append(col)
    return {b: X_num[cols] for b, cols in blocks.items() if cols}


def _label_metrics(y_true, y_pred, classes) -> dict:
    """Confusion matrix, accuracy, balanced accuracy, sensitivity/specificity (positive = classes[1])."""
    from sklearn.metrics import confusion_matrix as _cm
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = _cm(y_true, y_pred, labels=list(classes))
    acc = float(np.mean(y_true == y_pred) * 100.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        recalls = np.diag(cm) / cm.sum(axis=1)
    bal_acc = float(np.nanmean(recalls) * 100.0) if np.any(np.isfinite(recalls)) else float("nan")
    if len(classes) == 2:
        tn, fp, fn, tp = cm.ravel()
        sens = float(tp / (tp + fn) * 100.0) if (tp + fn) > 0 else float("nan")
        spec = float(tn / (tn + fp) * 100.0) if (tn + fp) > 0 else float("nan")
    else:
        sens = spec = bal_acc
    return {"cm": cm, "acc": acc, "bal_acc": bal_acc, "sens": sens, "spec": spec}


def _fit_multiblock_model(kind: str, X_input: pd.DataFrame, y_input, n_lvs: int, use_block_scale: bool) -> dict:
    """
    Обучение MB-PLS-DA ('mbpls') или SO-PLS ('sopls') по реальному API multiblock_chemometrics.
    Все метрики берутся из обученной модели: R2X/R2Y — обучение, Q2 — K-fold CV,
    Accuracy — обучение, Accuracy_CV — по CV-прогнозам. Неопределенные величины — NaN.
    """
    if multiblock_chemometrics is None:
        raise RuntimeError("modules.multiblock_chemometrics is not available")
    y_arr = np.asarray(y_input)
    blocks = _split_feature_blocks(X_input)
    if not blocks:
        raise ValueError("Нет числовых признаков для мультиблочной модели / No numeric features for a multi-block model.")
    block_names = list(blocks.keys())
    notes = []
    n_samples = len(y_arr)

    if kind == "mbpls":
        model = multiblock_chemometrics.MultiBlockPLSDA(
            n_components=n_lvs, scale_blocks=use_block_scale, autoscale=True
        ).fit(blocks, y_arr)
        if len(block_names) == 1:
            notes.append(f"Only one analytical block detected ({block_names[0]}): MB-PLS reduces to ordinary PLS-DA.")
        scores = model.super_scores_
        y_fit = model.y_fitted_
        y_cv = model.y_cv_pred_
        r2x = 100.0 * model.r2x_
        r2y = 100.0 * model.r2y_
        q2 = 100.0 * model.q2_
        vip_rows = [
            {"Descriptor": feat, "VIP": round(float(v), 3), "Block": b}
            for b in block_names for feat, v in zip(model.block_features[b], model.b_vip_[b])
        ]
        block_contribs = {b: round(100.0 * model.block_importance_[b], 1)
                          for b in block_names if _is_finite(model.block_importance_.get(b))}
        summary_df = model.get_summary_dataframe()
        axis_labels = ("Super-score t1", "Super-score t2")
        model_type = "Multi-Block PLS-DA"
        extra = {"Block_R2X": {b: 100.0 * v for b, v in model.block_r2x_.items()}}
        cv_scheme = f"{min(model.cv_folds, n_samples)}-fold"
    elif kind == "sopls":
        if len(block_names) < 2:
            raise ValueError(
                f"SO-PLS требует ≥ 2 аналитических блоков, обнаружен {len(block_names)} ({', '.join(block_names)}). / "
                f"SO-PLS needs at least 2 analytical blocks."
            )
        model = multiblock_chemometrics.SequentialOrthogonalizedPLS(
            n_components_per_block={b: int(n_lvs) for b in block_names},
            autoscale=True, scale_blocks=use_block_scale,
        ).fit(blocks, y_arr, block_order=block_names)
        score_parts = [model.block_scores[b] for b in block_names if model.block_scores[b].shape[1] > 0]
        scores = np.hstack(score_parts) if score_parts else np.zeros((n_samples, 0))
        comp_labels = [f"{b} t{i + 1}" for b in block_names for i in range(model.n_components_used_[b])]
        axis_labels = (comp_labels[0] if comp_labels else "t1", comp_labels[1] if len(comp_labels) > 1 else "t2")
        y_fit = model.y_fitted_
        y_cv = model.y_cv_pred_
        r2x = float("nan")  # для SO-PLS единый R2X не определен (блоки ортогонализуются последовательно)
        r2y = 100.0 * model.r2y_
        q2 = 100.0 * model.q2_
        vip_rows = [
            {"Descriptor": feat, "VIP": round(float(v), 3), "Block": b}
            for b in block_names for feat, v in zip(model.block_features[b], model.vip_[b])
        ]
        tot_inc = sum(v for v in model.r2_incremental.values() if _is_finite(v))
        block_contribs = ({b: round(100.0 * model.r2_incremental[b] / tot_inc, 1) for b in block_names}
                          if tot_inc > 1e-12 else {})
        summary_df = model.get_summary_dataframe()
        model_type = "Sequential & Orthogonalized PLS"
        extra = {
            "Incremental_R2Y": {b: 100.0 * v for b, v in model.r2_incremental.items()},
            "Cumulative_R2Y": {b: 100.0 * v for b, v in model.r2_cumulative.items()},
            "Cumulative_Q2": {b: 100.0 * v for b, v in model.q2_cumulative.items()},
            "Block_Order": block_names,
        }
        cv_scheme = f"{min(model.cv_folds, n_samples)}-fold"
    else:
        raise ValueError(f"Unknown multi-block model kind: {kind}")

    classes = model.classes_
    y_pred_cls = classes[np.argmax(y_fit, axis=1)]
    m_train = _label_metrics(y_arr, y_pred_cls, classes)
    if y_cv is not None and not np.any(np.isnan(y_cv)):
        m_cv = _label_metrics(y_arr, classes[np.argmax(y_cv, axis=1)], classes)
    else:
        m_cv = {"cm": None, "acc": float("nan"), "bal_acc": float("nan")}

    t1 = scores[:, 0] if scores.shape[1] > 0 else np.zeros(n_samples)
    t2 = scores[:, 1] if scores.shape[1] > 1 else np.zeros(n_samples)
    ell_x, ell_y = chemo_ml.compute_hotelling_ellipse(t1, t2)
    vip_df = pd.DataFrame(vip_rows, columns=["Descriptor", "VIP", "Block"]).sort_values(
        "VIP", ascending=False).reset_index(drop=True)

    res = {
        "model_type": model_type,
        "scores_t1": t1, "t1": t1, "scores_t2": t2, "t2": t2,
        "ell_x": ell_x, "ell_y": ell_y, "ellipse_x": ell_x, "ellipse_y": ell_y,
        "axis_labels": axis_labels,
        "R2X": r2x, "R2Y": r2y, "Q2": q2,
        "Accuracy": m_train["acc"], "Balanced_Accuracy": m_train["bal_acc"],
        "Sensitivity": m_train["sens"], "Specificity": m_train["spec"],
        "Confusion_Matrix": m_train["cm"],
        "Accuracy_CV": m_cv["acc"], "Balanced_Accuracy_CV": m_cv["bal_acc"],
        "Confusion_Matrix_CV": m_cv["cm"], "CV_Scheme": cv_scheme,
        "Block_Contributions": block_contribs,
        "Block_Summary_df": summary_df,
        "VIP_df": vip_df, "vip_df": vip_df,
        "y_pred": y_fit, "y_cv_pred": y_cv,
        "classes": classes, "is_multiclass": len(classes) > 2,
        "feature_names": [f for b in block_names for f in model.block_features[b]],
        "Warnings": list(model.warnings_) + notes,
    }
    res.update(extra)
    return res


# Полосы FTIR -> флаги MultiModalConstraints (1 = полоса наблюдается, -1 = не учитывать)
_ELUCID_FTIR_OPTIONS = {
    "1510 (Guaiacyl G-ring)": "ftir_aromatic_c_c",
    "1600 (Aromatic C=C)": "ftir_aromatic_c_c",
    "1720 (C=O carbonyl)": "ftir_carbonyl",
    "3400 (Phenolic OH)": "ftir_phenol_oh",
    "1030 (C-O ether / methoxy)": "ftir_ether_c_o",
}


def _build_elucidation_constraints(
    formula: str,
    ftir_selected,
    exact_mass=None,
    mass_tol_ppm: float = 2.0,
    nmr_pct=None,
    target_h_c=None,
    target_o_c=None,
    target_nosc=None,
):
    """
    Сборка MultiModalConstraints по реальному API structure_elucidation.
    nmr_pct: dict {aliphatic, o_alkyl, aromatic, carboxyl} в % (0-100) или None —
    модуль сравнивает доли углерода (0-1), поэтому значения делятся на 100.
    Невыбранные полосы FTIR = -1 (не учитываются), а не 0 («отсутствует»).
    """
    flags = {k: -1 for k in set(_ELUCID_FTIR_OPTIONS.values())}
    for opt in ftir_selected or []:
        key = _ELUCID_FTIR_OPTIONS.get(opt)
        if key:
            flags[key] = 1
    kwargs = dict(
        formula=str(formula).strip(),
        exact_mass=float(exact_mass) if _is_finite(exact_mass) and float(exact_mass) > 0 else 0.0,
        mass_tol_ppm=float(mass_tol_ppm) if _is_finite(mass_tol_ppm) and float(mass_tol_ppm) > 0 else 2.0,
        target_h_c=float(target_h_c) if _is_finite(target_h_c) else None,
        target_o_c=float(target_o_c) if _is_finite(target_o_c) else None,
        target_nosc=float(target_nosc) if _is_finite(target_nosc) else None,
        **flags,
    )
    if nmr_pct:
        kwargs.update(
            nmr_aliphatic_pct=float(nmr_pct.get("aliphatic", 0.0)) / 100.0,
            nmr_o_alkyl_pct=float(nmr_pct.get("o_alkyl", 0.0)) / 100.0,
            nmr_aromatic_pct=float(nmr_pct.get("aromatic", 0.0)) / 100.0,
            nmr_carboxyl_pct=float(nmr_pct.get("carboxyl", 0.0)) / 100.0,
        )
    return structure_elucidation.MultiModalConstraints(**kwargs)


def _elucidation_rows(candidates) -> list:
    """Табличное представление List[CandidateStructure]; NaN-оценки -> '—'."""
    rows = []
    for rank, c in enumerate(candidates, start=1):
        breakdown = getattr(c, "score_breakdown", {}) or {}
        row = {
            "Rank": rank,
            "Compound": getattr(c, "name", ""),
            "CID": getattr(c, "cid", None),
            "Formula": getattr(c, "formula", ""),
            "Exact mass": round(float(c.exact_mass), 5) if _is_finite(getattr(c, "exact_mass", None)) else None,
            "MMCS Score": _fmt_pct(getattr(c, "concordance_score", None)),
        }
        for k, v in breakdown.items():
            row[k] = _fmt_pct(v, 0)
        row["SMILES"] = getattr(c, "smiles", "")
        row["Source"] = getattr(c, "source", "")
        warns = getattr(c, "warnings", None) or []
        row["Warnings"] = "; ".join(str(w) for w in warns)
        rows.append(row)
    return rows


def _render_structure_elucidation(lang: str):
    """Поиск изомеров в PubChem по формуле и ранжирование по MMCS — только по кнопке."""
    c_el1, c_el2 = st.columns([1.5, 2.5])
    with c_el1:
        target_formula = st.text_input(
            "Брутто-формула (FT-ICR MS):" if lang == "ru" else "Target Formula (FT-ICR MS):",
            value="C9H10O3", key="elucid_formula",
        )
        exact_mass = st.number_input(
            "Точная нейтральная масса, Да (необязательно):" if lang == "ru" else "Exact neutral mass, Da (optional):",
            min_value=0.0, value=None, step=0.0001, format="%.5f", key="elucid_exact_mass",
        )
        mass_tol = st.number_input(
            "Допуск по массе, ppm:" if lang == "ru" else "Mass tolerance, ppm:",
            min_value=0.1, max_value=50.0, value=2.0, step=0.1, key="elucid_mass_tol",
        )
        ftir_sel = st.multiselect(
            "Детектированные полосы FTIR (см⁻¹):" if lang == "ru" else "Observed FTIR Bands (cm⁻¹):",
            options=list(_ELUCID_FTIR_OPTIONS.keys()),
            default=["1510 (Guaiacyl G-ring)", "1600 (Aromatic C=C)", "1720 (C=O carbonyl)"],
            key="elucid_ftir_bands",
            help=("Невыбранные полосы не учитываются (не считаются отсутствующими)." if lang == "ru"
                  else "Unselected bands are ignored (not treated as absent)."),
        )
        use_nmr = st.checkbox(
            "Задать распределение углерода 13C-NMR" if lang == "ru" else "Set 13C-NMR carbon distribution",
            value=False, key="elucid_use_nmr",
        )
        nmr_pct = None
        if use_nmr:
            nmr_pct = {
                "aliphatic": st.slider("C-алифатический 0-50 ppm (%)" if lang == "ru" else "Aliphatic C 0-50 ppm (%)", 0.0, 100.0, 20.0, 1.0, key="elucid_nmr_aliph"),
                "o_alkyl": st.slider("O-алкил 50-110 ppm (%)" if lang == "ru" else "O-alkyl C 50-110 ppm (%)", 0.0, 100.0, 10.0, 1.0, key="elucid_nmr_oalkyl"),
                "aromatic": st.slider("Ароматический 110-165 ppm (%)" if lang == "ru" else "Aromatic C 110-165 ppm (%)", 0.0, 100.0, 60.0, 1.0, key="elucid_nmr_arom"),
                "carboxyl": st.slider("Карбоксил 165-220 ppm (%)" if lang == "ru" else "Carboxyl C 165-220 ppm (%)", 0.0, 100.0, 10.0, 1.0, key="elucid_nmr_carb"),
            }
            nmr_sum = sum(nmr_pct.values())
            if abs(nmr_sum - 100.0) > 1.0:
                st.caption(
                    f"⚠️ Сумма долей углерода = {nmr_sum:.0f}% (ожидается 100%)." if lang == "ru"
                    else f"⚠️ Carbon fractions sum to {nmr_sum:.0f}% (expected 100%)."
                )
        target_h_c = st.number_input("Целевое H/C (CHNS-O, необязательно):" if lang == "ru" else "Target H/C (CHNS-O, optional):",
                                     min_value=0.0, max_value=4.0, value=None, step=0.01, key="elucid_target_hc")
        target_o_c = st.number_input("Целевое O/C (CHNS-O, необязательно):" if lang == "ru" else "Target O/C (CHNS-O, optional):",
                                     min_value=0.0, max_value=3.0, value=None, step=0.01, key="elucid_target_oc")
        run_elucid_btn = st.button("🚀 " + ("Ранжировать изомеры по MMCS" if lang == "ru" else "Rank Isomers via MMCS"),
                                   type="primary", key="btn_run_elucid")

    if run_elucid_btn:
        if not str(target_formula).strip():
            st.warning("Укажите брутто-формулу." if lang == "ru" else "Please enter a molecular formula.")
        else:
            try:
                with st.spinner("Поиск изомеров в PubChem..." if lang == "ru" else "Searching PubChem isomers..."):
                    constraints = _build_elucidation_constraints(
                        target_formula, ftir_sel, exact_mass=exact_mass, mass_tol_ppm=mass_tol,
                        nmr_pct=nmr_pct, target_h_c=target_h_c, target_o_c=target_o_c,
                    )
                    ranked = structure_elucidation.elucidate_candidates(constraints, custom_candidates=None, max_results=15)
                st.session_state["elucid_results"] = {
                    "formula": constraints.formula,
                    "rows": _elucidation_rows(ranked),
                    "status": getattr(ranked, "status", "ok" if ranked else "no_candidates"),
                    "message": getattr(ranked, "message", None),
                    "error": None,
                }
            except Exception as exc:
                st.session_state["elucid_results"] = {
                    "formula": str(target_formula), "rows": [], "status": "error", "message": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }

    with c_el2:
        saved = st.session_state.get("elucid_results")
        if saved is None:
            st.info(
                "Задайте ограничения и нажмите кнопку: изомеры будут получены из PubChem по брутто-формуле и ранжированы по MMCS."
                if lang == "ru" else
                "Set the constraints and press the button: isomers are retrieved from PubChem by formula and ranked by MMCS."
            )
        elif saved.get("error"):
            st.error(
                f"⚠️ Ошибка расшифровки структуры для {saved.get('formula')}: {saved['error']}" if lang == "ru"
                else f"⚠️ Structure elucidation failed for {saved.get('formula')}: {saved['error']}"
            )
        elif not saved.get("rows"):
            msg = saved.get("message") or (
                "Кандидаты не найдены." if lang == "ru" else "No candidate structures found."
            )
            st.info(f"ℹ️ {saved.get('formula')}: {msg}")
        else:
            st.caption(
                f"Кандидаты для {saved.get('formula')} (PubChem), ранжированы по MMCS; '—' — компонент не оценивался."
                if lang == "ru" else
                f"Candidates for {saved.get('formula')} (PubChem), ranked by MMCS; '—' = component not scored."
            )
            st.dataframe(pd.DataFrame(saved["rows"]), use_container_width=True, hide_index=True)
            best = saved["rows"][0]
            if best.get("MMCS Score") not in (None, "—"):
                st.success(
                    (f"🏆 **Топ-1 структурный кандидат:** `{best['Compound']}` (MMCS = **{best['MMCS Score']}**)")
                    if lang == "ru" else
                    (f"🏆 **Top-1 structural candidate:** `{best['Compound']}` (MMCS = **{best['MMCS Score']}**)")
                )


def render_chemo_ml_studio(T: dict, lang: str):
    """Render Module 3: Multimodal Data Fusion & Advanced Chemometrics Studio."""
    st.title(T[lang]["ml_title"])
    st.caption(T[lang]["ml_subtitle"])

    with st.popover("ℹ️ " + ("Руководство: Что такое Data Fusion (Слияние данных) и зачем это нужно?" if lang == "ru" else "Guide: Multiblock Data Fusion & Chemometrics"), width="stretch"):
        st.markdown(r"""
### 🧬 Концепция Data Fusion (Многоблочная хемометрика)

При анализе природных водных объектов (Байкал, притоки) и антропогенных отходов (сульфатный шлам-лигнин БЦБК) ни один спектральный метод в отдельности не дает исчерпывающей картины:

| Аналитический метод | Преимущества | Ограничения |
| :--- | :--- | :--- |
| **3D EEM Флуоресценция** | Экспрессный анализ, селективность к флуорофорам (гуминовые и белковые пулы) | Низкое спектральное разрешение, широкие перекрывающиеся полосы |
| **УФ-Вид (UV-Vis)** | Интегральные оптические индексы ($SUVA_{254}$, $E_2/E_3$, наклон $S_{275-295}$) | Интегральный отклик, не разделяет индивидуальные химические компоненты |
| **FT-ICR MS** | Ультравысокое разрешение ($R > 400\,000$), тысячи индивидуальных брутто-формул | Высокая стоимость, трудоемкость, селективность ионизации |

---

### 🔀 Стратегии слияния блоков (Data Fusion):

1. **Low-Level Fusion (Низкоуровневое слияние):**
   * Все таблицы дескрипторов склеиваются по строкам (образцам) в единую широкую матрицу.
   * **Масштабирование $1/\sqrt{P}$ (Block Scaling):** Чтобы блок FT-ICR (сотни ячеек/формул) математически не заглушил оптический блок (несколько индексов), каждый блок делится на корень из числа его переменных. Все аналитические платформы получают равный начальный вес.

2. **Mid-Level Fusion (Среднеуровневое слияние):**
   * Из каждого блока сначала независимо извлекаются скрытые латентные факторы (главные компоненты PCA или PARAFAC-оценки $C_1, C_2, C_3$).
   * Затем полученные сжатые векторы объединяются для финальной классификации.

---

### 🎯 Результат моделирования:
* **PLS-DA / OPLS-DA / MB-PLS:** Разделение образцов на классы (например, *Фоновый Байкал* vs *Шлам-лигнин*).
* **VIP-биомаркеры (Variable Importance in Projection):** Выявление конкретных формул и оптических параметров с $VIP > 1.0$, вносящих определяющий вклад в экологическое состояние водоема.
""" if lang == "ru" else r"""
### 🧬 Multiblock Data Fusion Concept in Environmental Science

In monitoring aquatic ecosystems (Lake Baikal) and industrial pulp waste (kraft sludge lignin), no single analytical technique provides the complete picture:

| Analytical Method | Strengths | Limitations |
| :--- | :--- | :--- |
| **3D EEM Fluorescence** | Rapid screening, selective for aromatic & protein fluorophores | Low spectral resolution, broad overlapping peaks |
| **UV-Vis Spectrophotometry** | Bulk optical indices ($SUVA_{254}$, $E_2/E_3$, slope $S_{275-295}$) | Non-specific, cannot distinguish individual molecules |
| **FT-ICR Mass Spectrometry** | Ultra-high resolution ($R > 400\,000$), thousands of elemental formulas | High instrument cost, ionization selectivity |

---

### 🔀 Data Fusion Strategies:

1. **Low-Level Fusion:** Concatenation of feature blocks with $1/\sqrt{P}$ block scaling to prevent high-dimensional mass spectra from dominating optical metrics.
2. **Mid-Level Fusion:** Independent extraction of latent factors (PCA / PARAFAC components) followed by unified classification.

---

### 🎯 Objective:
Accurate discrimination of pristine vs contaminated waters and non-target identification of high-VIP environmental markers ($VIP > 1.0$).
""")

    if not CHEMO_ML_AVAILABLE or chemo_ml is None:
        st.error(T[lang]["ml_err_missing"])
        st.stop()

    st.subheader(T[lang]["ml_sec1_title"])

    # Выбор источника данных
    data_source_mode = st.radio(
        "Источник мультимодальных данных:" if lang == "ru" else "Multimodal Data Source:",
        [T[lang]["ml_src_session"], T[lang]["ml_src_files"], T[lang]["ml_src_batch"], T[lang]["ml_src_benchmark"]],
        horizontal=True,
        key="ml_data_source_mode_radio",
    )

    # 1. Сборка из сессии
    if data_source_mode == T[lang]["ml_src_session"]:
        assigned_spectra = {
            k: v["assigned_df"] for k, v in st.session_state.get("spectra_db", {}).items()
            if v.get("assigned_df") is not None and not v["assigned_df"].empty
        }
        eem_df = st.session_state.get("eem_ml_descriptors", None)
        uv_df = st.session_state.get("uv_ml_descriptors", None)
        ftir_df = st.session_state.get("ftir_ml_descriptors", None)
        nmr_df = st.session_state.get("nmr_ml_descriptors", None)
        thermal_df = st.session_state.get("thermal_ml_descriptors", None)
        sec_df = st.session_state.get("sec_ml_descriptors", None)
        elem_df = st.session_state.get("elemental_ml_descriptors", None)

        n_fticr_samples = len(st.session_state["fticr_batch_summary"]) if ("fticr_batch_summary" in st.session_state and not st.session_state["fticr_batch_summary"].empty) else len(assigned_spectra)
        st.info(
            f"📊 **{'Доступные аналитические модальности в сессии:' if lang == 'ru' else 'Available Analytical Modalities in Session:'}** "
            f"FT-ICR MS: **{n_fticr_samples}** | EEM: **{len(eem_df) if eem_df is not None else 0}** | "
            f"UV-Vis: **{len(uv_df) if uv_df is not None else 0}** | "
            f"FTIR: **{len(ftir_df) if ftir_df is not None else 0}** | "
            f"NMR: **{len(nmr_df) if nmr_df is not None else 0}** | "
            f"Thermal: **{len(thermal_df) if thermal_df is not None else 0}** | "
            f"SEC: **{len(sec_df) if sec_df is not None else 0}** | "
            f"CHNS-O: **{len(elem_df) if elem_df is not None else 0}**"
        )

        if st.button(T[lang]["ml_btn_assemble_session"], type="primary", key="btn_assemble_session"):
            if not assigned_spectra and ("fticr_batch_summary" not in st.session_state or st.session_state["fticr_batch_summary"].empty) and (eem_df is None or eem_df.empty) and (uv_df is None or uv_df.empty) and (ftir_df is None or ftir_df.empty) and (nmr_df is None or nmr_df.empty) and (thermal_df is None or thermal_df.empty) and (sec_df is None or sec_df.empty) and (elem_df is None or elem_df.empty):
                st.warning(T[lang]["ml_session_need_more"])
            else:
                if "fticr_batch_summary" in st.session_state and not st.session_state["fticr_batch_summary"].empty:
                    df_ms_assembled = st.session_state["fticr_batch_summary"]
                else:
                    fticr_rows = []
                    for s_name, a_df in assigned_spectra.items():
                        desc = chemo_ml.extract_fticr_descriptors(a_df, s_name)
                        if desc:
                            fticr_rows.append(desc)
                    df_ms_assembled = pd.DataFrame(fticr_rows) if fticr_rows else pd.DataFrame()

                merged_df = chemo_ml.merge_feature_blocks(df_ms_assembled, eem_df, df_uv=uv_df, df_ftir=ftir_df, df_nmr=nmr_df, df_thermal=thermal_df, df_sec=sec_df, df_elem=elem_df)
                if not merged_df.empty:
                    if "Class_Target" not in merged_df.columns:
                        merged_df["Class_Target"] = "Unassigned"
                    st.session_state["fused_data"] = merged_df
                    st.session_state["fused_source"] = "Сессионные спектры (8 модальностей)" if lang == "ru" else "Session Spectra (8 Modalities)"
                    st.success(f"Успешно объединено образцов: {len(merged_df)}" if lang == "ru" else f"Successfully assembled samples: {len(merged_df)}")
                    st.rerun()
                else:
                    st.warning("Не удалось сопоставить образцы между модальностями по Sample_ID." if lang == "ru" else "Failed to match samples across modalities by Sample_ID.")

    # 2. Загрузка внешних файлов
    elif data_source_mode == T[lang]["ml_src_files"]:
        upload_type = st.radio(
            T[lang]["ml_uploader_mode"],
            [T[lang]["ml_upload_two"], T[lang]["ml_upload_single"]],
            horizontal=True,
            key="ml_upload_type_radio"
        )
        if upload_type == T[lang]["ml_upload_two"]:
            col_u1, col_u2, col_u3, col_u4, col_u5, col_u6, col_u7, col_u8 = st.columns(8)
            with col_u1:
                f_ms = st.file_uploader(
                    T[lang]["ml_up_ms"],
                    type=["csv", "tsv", "txt"],
                    key="up_ms_features",
                    help="Таблица дескрипторов FT-ICR (Sample_ID, 20 ячеек, AI, DBE).",
                )
            with col_u2:
                f_eem = st.file_uploader(
                    T[lang]["ml_up_eem"],
                    type=["csv", "tsv", "txt"],
                    key="up_eem_features",
                    help="Таблица дескрипторов EEM (Sample_ID, FI, HIX, C1..C3).",
                )
            with col_u3:
                f_uv = st.file_uploader(
                    T[lang]["ml_up_uv"],
                    type=["csv", "tsv", "txt"],
                    key="up_uv_features",
                    help="Таблица дескрипторов UV-Vis (Sample_ID, A254, E2/E3, SR, Mw).",
                )
            with col_u4:
                f_ftir = st.file_uploader(
                    T[lang]["ml_up_ftir"],
                    type=["csv", "tsv", "txt"],
                    key="up_ftir_features",
                    help="Таблица дескрипторов FTIR (Sample_ID, индексы, площади).",
                )
            with col_u5:
                f_nmr = st.file_uploader(
                    T[lang]["ml_up_nmr"],
                    type=["csv", "tsv", "txt"],
                    key="up_nmr_features",
                    help="Таблица дескрипторов 13C ЯМР (Sample_ID, fa, HB/HI, %C).",
                )
            with col_u6:
                f_thermal = st.file_uploader(
                    T[lang]["ml_up_thermal"],
                    type=["csv", "tsv", "txt"],
                    key="up_thermal_features",
                    help="Таблица дескрипторов Thermal (Sample_ID, S/G, TI, T50).",
                )
            with col_u7:
                f_sec = st.file_uploader(
                    T[lang]["ml_up_sec"],
                    type=["csv", "tsv", "txt"],
                    key="up_sec_features",
                    help="Таблица дескрипторов SEC/GPC (Sample_ID, Mn, Mw, Đ, Frac).",
                )
            with col_u8:
                f_elem = st.file_uploader(
                    T[lang]["ml_up_elemental"],
                    type=["csv", "tsv", "txt"],
                    key="up_elem_features",
                    help="Таблица дескрипторов Elemental CHNS-O (Sample_ID, C, H, N, S, O, H/C).",
                )

            st.info(
                "💡 **Подсказка:** Для Модуля 3 требуются сводные таблицы дескрипторов по образцам из каталога `demo_data/`."
                if lang == "ru" else
                "💡 **Tip:** Module 3 requires summary descriptor tables across samples from `demo_data/`."
            )

            if f_ms or f_eem or f_uv or f_ftir or f_nmr or f_thermal or f_sec or f_elem:
                try:
                    df_up_ms = pd.read_csv(f_ms) if f_ms else None
                    df_up_eem = pd.read_csv(f_eem) if f_eem else None
                    df_up_uv = pd.read_csv(f_uv) if f_uv else None
                    df_up_ftir = pd.read_csv(f_ftir) if f_ftir else None
                    df_up_nmr = pd.read_csv(f_nmr) if f_nmr else None
                    df_up_thermal = pd.read_csv(f_thermal) if f_thermal else None
                    df_up_sec = pd.read_csv(f_sec) if f_sec else None
                    df_up_elem = pd.read_csv(f_elem) if f_elem else None
                    merged = chemo_ml.merge_feature_blocks(
                        df_up_ms, df_up_eem, df_up_uv,
                        df_ftir=df_up_ftir, df_nmr=df_up_nmr,
                        df_thermal=df_up_thermal, df_sec=df_up_sec,
                        df_elem=df_up_elem
                    )
                    if not merged.empty:
                        if "Class_Target" not in merged.columns:
                            merged["Class_Target"] = "Unassigned"
                        st.session_state["fused_data"] = merged
                        src_names = [f.name for f in [f_ms, f_eem, f_uv, f_ftir, f_nmr, f_thermal, f_sec, f_elem] if f is not None]
                        st.session_state["fused_source"] = " + ".join(src_names)
                except Exception as e:
                    st.error(f"⚠️ Ошибка загрузки файлов: {e}")
        else:
            f_single = st.file_uploader(
                T[lang]["ml_up_single"],
                type=["csv", "tsv", "txt"],
                key="up_single_features",
                help="Единая мультимодальная матрица признаков.",
            )
            st.info(
                "💡 **Подсказка:** Для единого файла используйте `demo_data/multimodal_ml/chemo_unified_multimodal.csv`."
                if lang == "ru" else
                "💡 **Tip:** For a single file, use `demo_data/multimodal_ml/chemo_unified_multimodal.csv`."
            )
            if f_single:
                try:
                    df_s = pd.read_csv(f_single)
                    if "Sample_ID" not in df_s.columns:
                        raise KeyError("В таблице отсутствует колонка 'Sample_ID'.")
                    if "Class_Target" not in df_s.columns:
                        df_s["Class_Target"] = "Unassigned"
                    st.session_state["fused_data"] = df_s
                    st.session_state["fused_source"] = f_single.name
                except Exception as e:
                    st.error(f"⚠️ Ошибка чтения файла: {e}")

    # 3. Автономный пакетный скрининг директорий
    elif data_source_mode == T[lang]["ml_src_batch"]:
        if not BATCH_SCREENER_AVAILABLE or batch_screener is None:
            st.error(
                "⚠️ Модуль `batch_screener.py` не доступен."
                if lang == "ru" else
                "⚠️ `batch_screener.py` module is not available."
            )
        else:
            st.caption(T[lang]["batch_screener_desc"])
            batch_input_mode = st.radio(
                T[lang]["batch_source_type_label"],
                [T[lang]["batch_src_folder"], T[lang]["batch_src_upload"]],
                horizontal=True,
                key="batch_input_mode_radio"
            )

            if batch_input_mode == T[lang]["batch_src_folder"]:
                col_b1, col_b2 = st.columns([3, 1])
                with col_b1:
                    batch_dir_path = st.text_input(
                        T[lang]["batch_dir_label"],
                        value="demo_data",
                        key="batch_dir_path_input"
                    )
                with col_b2:
                    st.write("")
                    st.write("")
                    batch_recursive = st.checkbox(
                        T[lang]["batch_recursive_label"],
                        value=True,
                        key="batch_recursive_chk"
                    )

                if not LOCAL_MODE:
                    st.caption(
                        "Веб-режим: доступна только папка demo_data/. Для своих данных используйте загрузку файлов."
                        if lang == "ru" else
                        "Web mode: only demo_data/ can be scanned. Use file upload for your own data."
                    )

                run_batch_dir = st.button(T[lang]["batch_run_btn"], type="primary", key="btn_run_batch_screening")
                if run_batch_dir and not _is_allowed_batch_dir(batch_dir_path):
                    st.error("Каталог вне demo_data/ недоступен в веб-режиме." if lang == "ru" else "Directories outside demo_data/ are not available in web mode.")
                    run_batch_dir = False

                if run_batch_dir:
                    progress_bar = st.progress(0.0)
                    status_text = st.empty()
                    def _prog_cb(frac: float, msg: str):
                        progress_bar.progress(min(max(frac, 0.0), 1.0))
                        status_text.text(msg)

                    try:
                        res = batch_screener.batch_screen_directory(
                            batch_dir_path,
                            recursive=batch_recursive,
                            progress_callback=_prog_cb,
                        )
                        progress_bar.progress(1.0)
                        status_text.text("Готово!" if lang == "ru" else "Done!")
                        st.session_state["batch_screening_results"] = res
                        st.success(
                            T[lang]["batch_success_msg"].format(
                                n_files=res["statistics"]["total_files"],
                                n_samples=res["statistics"]["unique_samples"]
                            )
                        )
                    except Exception as exc:
                        st.error(f"Ошибка при скрининге: {exc}" if lang == "ru" else f"Screening error: {exc}")

            else:
                uploaded_batch_files = st.file_uploader(
                    T[lang]["batch_upload_label"],
                    type=["csv", "tsv", "txt", "xy", "jdx", "dx"],
                    accept_multiple_files=True,
                    key="batch_uploaded_files_widget"
                )
                if uploaded_batch_files and st.button(T[lang]["batch_run_btn"], type="primary", key="btn_run_batch_screening_upload"):
                    files_tuples = [(f.name, f.getvalue()) for f in uploaded_batch_files]
                    progress_bar = st.progress(0.0)
                    status_text = st.empty()
                    def _prog_cb(frac: float, msg: str):
                        progress_bar.progress(min(max(frac, 0.0), 1.0))
                        status_text.text(msg)

                    try:
                        res = batch_screener.batch_screen_files(files_tuples, progress_callback=_prog_cb)
                        progress_bar.progress(1.0)
                        status_text.text("Готово!" if lang == "ru" else "Done!")
                        st.session_state["batch_screening_results"] = res
                        st.success(
                            T[lang]["batch_success_msg"].format(
                                n_files=res["statistics"]["total_files"],
                                n_samples=res["statistics"]["unique_samples"]
                            )
                        )
                    except Exception as exc:
                        st.error(f"Ошибка при обработке файлов: {exc}" if lang == "ru" else f"File processing error: {exc}")

            batch_res = st.session_state.get("batch_screening_results", None)
            if batch_res is not None:
                stats = batch_res.get("statistics", {})
                st.markdown("---")
                c_m1, c_m2, c_m3, c_m4 = st.columns(4)
                c_m1.metric(T[lang]["batch_files_count"], stats.get("total_files", 0))
                c_m2.metric(T[lang]["batch_success_count"], stats.get("successful", 0))
                c_m3.metric(T[lang]["batch_samples_count"], stats.get("unique_samples", 0))
                c_m4.metric(T[lang]["batch_modalities_count"], len(stats.get("modalities_found", [])))

                if stats.get("modalities_found"):
                    mods_str = " • ".join([f"`{m}`" for m in stats["modalities_found"]])
                    st.markdown(f"**{'Распознанные методы:' if lang == 'ru' else 'Detected Modalities:'}** {mods_str}")

                st.markdown(f"**{T[lang]['batch_manifest_title']}**")
                st_df(batch_res["summary_df"], height=220)

                col_act1, col_act2 = st.columns([1, 1])
                with col_act1:
                    if st.button(T[lang]["batch_use_ml_btn"], type="primary", key="btn_apply_batch_to_ml"):
                        st.session_state["fused_data"] = batch_res["fused_df"]
                        st.session_state["fused_source"] = (
                            f"Batch Screening ({stats.get('unique_samples', 0)} проб, {len(stats.get('modalities_found', []))} методов)"
                            if lang == "ru" else
                            f"Batch Screening ({stats.get('unique_samples', 0)} samples, {len(stats.get('modalities_found', []))} modalities)"
                        )
                        st.success("Матрица признаков успешно передана в классификатор ML!" if lang == "ru" else "Feature matrix successfully dispatched to ML Classifier!")
                        st.rerun()

                with col_act2:
                    try:
                        zip_data = batch_screener.export_batch_results_zip(batch_res)
                        st.download_button(
                            label=T[lang]["batch_dl_zip_btn"],
                            data=zip_data,
                            file_name="ChemoSuite_Batch_Screening_Archive.zip",
                            mime="application/zip",
                            key="btn_download_batch_zip"
                        )
                    except Exception as exc:
                        st.error(f"Ошибка подготовки архива: {exc}" if lang == "ru" else f"Archive packaging error: {exc}")

    # 4. Синтетический бенчмарк
    else:
        if st.button(T[lang]["ml_load_demo_btn"], type="primary", key="btn_ml_load_demo_main"):
            demo_df, demo_y = chemo_ml.generate_multimodal_benchmark()
            demo_df["Class_Target"] = demo_y
            st.session_state["fused_data"] = demo_df
            st.session_state["fused_source"] = T[lang]["ml_demo_source_name"]
            st.rerun()

    # Отображение активного датасета и редактора классов
    fused_df = st.session_state.get("fused_data", None)
    if fused_df is None:
        st.info(T[lang]["ml_info_no_data"])
    else:
        src_name = st.session_state.get("fused_source", T[lang]["ml_custom_source_name"])
        st.markdown(T[lang]["ml_active_dataset_info"].format(src=src_name, n=len(fused_df)))
        st.caption(T[lang]["ml_classes_caption"])

        fused_df_display = fused_df.copy()
        if "Class_Target" in fused_df_display.columns:
            fused_df_display["Class_Target"] = fused_df_display["Class_Target"].astype(str)

        edited_df = st.data_editor(
            fused_df_display,
            column_config={
                "Class_Target": st.column_config.TextColumn(
                    T[lang]["ml_col_class_target"],
                    required=True,
                    help="Метка класса (например: 0, 1, 2 или Baikal, Lignin, Sediment)" if lang == "ru" else "Class label (e.g. 0, 1, 2 or Baikal, Lignin, Sediment)",
                )
            },
            disabled=[c for c in fused_df_display.columns if c != "Class_Target"],
            key="ml_fused_editor",
        )

        group_candidates = [c for c in edited_df.columns if c.lower() in {"group", "group_id", "sample_group", "replicate_group"}]
        group_column = st.selectbox(
            "Группировка повторов / Replicate grouping",
            [None] + group_candidates,
            format_func=lambda value: value or ("Без группировки" if lang == "ru" else "No grouping"),
            key="ml_group_column_sel",
        )
        metadata_columns = {"Sample_ID", "Class_Target", *group_candidates}
        # Методологическое предупреждение при малом N (p >> n)
        feat_cols_check = [c for c in edited_df.columns if c not in metadata_columns]
        if len(edited_df) < 20 and len(feat_cols_check) > len(edited_df):
            st.info(
                f"ℹ️ **Методологическое замечание ($p \\gg n$):** Выборка содержит {len(edited_df)} образцов при {len(feat_cols_check)} признаках. "
                f"В многомерных моделях (PLS-DA / OPLS-DA) при малом $N$ возможно переобучение и завышенное разделение классов. "
                f"Для надежных геохимических выводов в публикациях рекомендуется использовать выборку $N \\ge 30$."
                if lang == "ru"
                else f"ℹ️ **Methodological Note ($p \\gg n$):** Dataset contains {len(edited_df)} samples across {len(feat_cols_check)} descriptors. "
                f"High-dimensional models (PLS-DA / OPLS-DA) risk over-optimistic class separation at small $N$. "
                f"For publication-grade geochemical conclusions, a sample size of $N \\ge 30$ is recommended."
            )

        st.markdown("---")
        st.subheader(T[lang]["ml_sec2_title"])

        model_options = [T[lang]["ml_model_plsda"], T[lang]["ml_model_oplsda"], T[lang]["ml_model_splsda"]]
        if MULTIBLOCK_AVAILABLE:
            model_options.append("Multi-Block PLS-DA (MB-PLS)")
            model_options.append("Sequential & Orthogonalized PLS (SO-PLS)")

        col_m1, col_m2 = st.columns([1.5, 2.5])
        with col_m1:
            model_type_sel = st.selectbox(
                T[lang]["ml_model_type_label"],
                model_options,
                index=0,
                key="ml_model_arch_select",
            )
            is_opls = (model_type_sel == T[lang]["ml_model_oplsda"])
            is_spls = (model_type_sel == T[lang]["ml_model_splsda"])
            is_mbpls = (model_type_sel == "Multi-Block PLS-DA (MB-PLS)")
            is_sopls = (model_type_sel == "Sequential & Orthogonalized PLS (SO-PLS)")

        feat_cols_all = [c for c in edited_df.columns if c not in metadata_columns]
        feat_count_total = max(1, len(feat_cols_all))
        max_allowed_lvs = max(2, min(getattr(chemo_ml, "MAX_PLS_COMPONENTS", 5), len(edited_df) - 1, feat_count_total))
        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            strategy_choice = st.selectbox(
                T[lang]["ml_strategy_label"],
                [T[lang]["ml_strat_low"], T[lang]["ml_strat_mid"]],
                index=0,
                key="pls_strategy_select",
            )
            strat_code = "mid_level" if strategy_choice == T[lang]["ml_strat_mid"] else "low_level"
        with col_p2:
            if is_opls:
                max_ortho = max(0, min(3, len(edited_df) - 2))
                # 0 ортогональных компонент допустимо (OPLS == 1-компонентный PLS-DA)
                n_ortho = st.slider(T[lang]["ml_ortho_slider"], min_value=0, max_value=max(1, max_ortho), value=min(1, max_ortho), key="opls_ortho_slider")
                use_perm = False
            elif is_spls:
                if max_allowed_lvs > 2:
                    n_lvs = st.slider(
                        T[lang]["ml_lvs_slider"],
                        min_value=2,
                        max_value=max_allowed_lvs,
                        value=min(2, max_allowed_lvs),
                        key="spls_lvs_slider",
                        help=f"Ограничение LVs: [2, {max_allowed_lvs}]" if lang == "ru" else f"LVs bounds: [2, {max_allowed_lvs}]",
                    )
                else:
                    n_lvs = 2
                    st.caption(f"{T[lang]['ml_lvs_slider']} **2** (диапазон: 2..{max_allowed_lvs})" if lang == "ru" else f"{T[lang]['ml_lvs_slider']} **2** (bounds: 2..{max_allowed_lvs})")
                max_keep = max(4, min(50, feat_count_total))
                keep_x_val = st.slider(T[lang]["ml_spls_keep_slider"], min_value=3, max_value=max_keep, value=min(15, max_keep), step=1, key="spls_keep_slider") if max_keep > 3 else min(3, feat_count_total)
                use_perm = False
            elif is_mbpls or is_sopls:
                if max_allowed_lvs > 2:
                    n_lvs = st.slider(
                        T[lang]["ml_lvs_slider"],
                        min_value=2,
                        max_value=max_allowed_lvs,
                        value=min(2, max_allowed_lvs),
                        key="mb_pls_lvs_slider",
                        help=f"Ограничение LVs: [2, {max_allowed_lvs}]" if lang == "ru" else f"LVs bounds: [2, {max_allowed_lvs}]",
                    )
                else:
                    n_lvs = 2
                    st.caption(f"{T[lang]['ml_lvs_slider']} **2** (диапазон: 2..{max_allowed_lvs})" if lang == "ru" else f"{T[lang]['ml_lvs_slider']} **2** (bounds: 2..{max_allowed_lvs})")
                st.caption(
                    ("Мультиблочная модель использует блоки напрямую (стратегия слияния не применяется). "
                     + ("SO-PLS: число LV задается для каждого блока; порядок блоков = порядок колонок." if is_sopls else ""))
                    if lang == "ru" else
                    ("Multi-block models use the blocks directly (fusion strategy is not applied). "
                     + ("SO-PLS: LVs are per block; block order = column order." if is_sopls else ""))
                )
                use_perm = False
            else:
                if max_allowed_lvs > 2:
                    n_lvs = st.slider(
                        T[lang]["ml_lvs_slider"],
                        min_value=2,
                        max_value=max_allowed_lvs,
                        value=min(2, max_allowed_lvs),
                        key="pls_lvs_slider",
                        help=f"Ограничение LVs: [2, {max_allowed_lvs}]" if lang == "ru" else f"LVs bounds: [2, {max_allowed_lvs}]",
                    )
                else:
                    n_lvs = 2
                    st.caption(f"{T[lang]['ml_lvs_slider']} **2** (диапазон: 2..{max_allowed_lvs})" if lang == "ru" else f"{T[lang]['ml_lvs_slider']} **2** (bounds: 2..{max_allowed_lvs})")
                use_perm = st.checkbox(T[lang]["ml_perm_chk"], value=True, key="pls_perm_chk")
                n_perm_iter = st.select_slider(
                    "Число пермутаций / Permutations" if lang == "ru" else "Permutation Iterations",
                    options=[50, 100, 200, 500, 1000],
                    value=100,
                    key="pls_perm_iter_slider",
                ) if use_perm else 50
        with col_p3:
            use_block_scale = st.checkbox(T[lang]["ml_block_scale"], value=True, key="pls_block_scale_chk")
            st.write("")
            run_btn_label = "🚀 " + ("Обучить модель" if lang == "ru" else "Fit Model") + f" ({model_type_sel.split('(')[0].strip()})"
            run_model = st.button(run_btn_label, type="primary", key="btn_run_chemo_model")

        if run_model:
            feat_cols = [c for c in edited_df.columns if c not in metadata_columns]
            X_input = edited_df[feat_cols]
            y_input = edited_df["Class_Target"].values
            groups_input = edited_df[group_column].values if group_column else None

            unique_classes = np.unique(y_input)
            if any(str(label).strip().lower() in {"", "unassigned", "nan", "none"} for label in y_input):
                st.warning("Назначьте класс каждому образцу перед обучением." if lang == "ru" else "Assign a class to every sample before training.")
            elif len(unique_classes) < 2:
                st.warning(T[lang]["ml_warn_two_classes"])
            elif is_opls and len(unique_classes) > 2:
                st.warning(T[lang]["ml_warn_opls_binary"])
            else:
                try:
                    with st.spinner(T[lang]["ml_spinner"]):
                        if (is_mbpls or is_sopls) and MULTIBLOCK_AVAILABLE:
                            if groups_input is not None:
                                st.warning("Групповая кросс-валидация пока не поддерживается для мультиблочных моделей." if lang == "ru" else "Grouped cross-validation is not yet supported for multiblock models.")
                            res = _fit_multiblock_model(
                                "mbpls" if is_mbpls else "sopls", X_input, y_input, n_lvs, use_block_scale
                            )
                            st.session_state["pls_results"] = res
                            st.session_state["pls_sample_ids"] = edited_df["Sample_ID"].values
                            st.session_state["pls_y_input"] = y_input
                            st.session_state["perm_results"] = None
                        elif is_opls:
                            res = chemo_ml.train_oplsda_model(X_input, y_input, n_ortho=n_ortho, fusion_strategy=strat_code, block_scaling=use_block_scale, groups=groups_input)
                            st.session_state["pls_results"] = res
                            st.session_state["pls_sample_ids"] = edited_df["Sample_ID"].values
                            st.session_state["pls_y_input"] = y_input
                            st.session_state["perm_results"] = None
                        elif is_spls:
                            res = chemo_ml.train_splsda_model(X_input, y_input, n_components=n_lvs, keep_x=keep_x_val, fusion_strategy=strat_code, block_scaling=use_block_scale, groups=groups_input)
                            st.session_state["pls_results"] = res
                            st.session_state["pls_sample_ids"] = edited_df["Sample_ID"].values
                            st.session_state["pls_y_input"] = y_input
                            st.session_state["perm_results"] = None
                        else:
                            res = chemo_ml.train_plsda_model(X_input, y_input, n_components=n_lvs, fusion_strategy=strat_code, block_scaling=use_block_scale, groups=groups_input)
                            st.session_state["pls_results"] = res
                            st.session_state["pls_sample_ids"] = edited_df["Sample_ID"].values
                            st.session_state["pls_y_input"] = y_input
                            if use_perm and groups_input is None:
                                perm_res = chemo_ml.run_permutation_test(X_input, y_input, n_components=n_lvs, n_permutations=n_perm_iter, fusion_strategy=strat_code, block_scaling=use_block_scale)
                                st.session_state["perm_results"] = perm_res
                            else:
                                st.session_state["perm_results"] = None
                                if use_perm and groups_input is not None:
                                    st.warning("Пермутационный тест для групп пока недоступен." if lang == "ru" else "Permutation testing for grouped samples is not yet available.")

                except ValueError as val_err:
                    st.session_state["pls_results"] = None
                    st.error(T[lang]["ml_warn_input"].format(err=val_err))
                except Exception as fit_err:
                    # Любой сбой обучения показываем пользователю, а не скрываем
                    st.session_state["pls_results"] = None
                    st.error(
                        (f"⚠️ Ошибка обучения модели ({type(fit_err).__name__}): {fit_err}")
                        if lang == "ru" else
                        (f"⚠️ Model fitting failed ({type(fit_err).__name__}): {fit_err}")
                    )

        # Вывод результатов
        res = st.session_state.get("pls_results", None)
        if res is not None:
            sample_ids_curr = st.session_state.get("pls_sample_ids", edited_df["Sample_ID"].values)
            y_curr = st.session_state.get("pls_y_input", edited_df["Class_Target"].values)
            curr_model_type = res.get("model_type", "PLS-DA")
            is_model_opls = (curr_model_type == "OPLS-DA")

            t1_vals = res.get("t1", res.get("scores_t1"))
            t2_vals = res.get("t2", res.get("scores_t2"))
            t3_vals = res.get("t3", res.get("scores_t3", None))
            ell_x = res.get("ell_x", res.get("ellipse_x", np.array([])))
            ell_y = res.get("ell_y", res.get("ellipse_y", np.array([])))
            vip_df = res.get("VIP_df", res.get("vip_df", pd.DataFrame()))
            perm_res = st.session_state.get("perm_results", None)

            unique_cls = list(pd.unique(y_curr))
            palette = ["#D62728", "#0020C2", "#2CA02C", "#FF7F0E", "#9467BD", "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF"]
            cls_color_map = {str(c): palette[i % len(palette)] for i, c in enumerate(unique_cls)}
            point_colors = [cls_color_map.get(str(c), "#7F7F7F") for c in y_curr]

            st.markdown("---")
            st.subheader(f"{T[lang]['ml_sec3_title']} ({curr_model_type})")

            for w_msg in res.get("Warnings", []) or []:
                st.warning(f"⚠️ {w_msg}")

            m1, m2, m3, m4 = st.columns(4)
            if is_model_opls:
                m1.metric(f"{T[lang]['ml_m_r2x_pred']} / {T[lang]['ml_m_r2x_ortho']}", f"{_fmt_pct(res.get('R2X_pred'))} / {_fmt_pct(res.get('R2X_ortho'))}")
            else:
                m1.metric(
                    T[lang]["ml_m_r2x"], _fmt_pct(res.get("R2X")),
                    help=None if _is_finite(res.get("R2X")) else (
                        "Для данной модели единый R²X не определен." if lang == "ru" else "A single R²X is not defined for this model."
                    ),
                )
            m2.metric(T[lang]["ml_m_r2y"], _fmt_pct(res.get("R2Y")))
            q2_val = res.get("Q2")
            q2_help = (f"Схема кросс-валидации: {res.get('CV_Scheme', '—')}" if lang == "ru"
                       else f"Cross-validation scheme: {res.get('CV_Scheme', '—')}")
            if _is_finite(q2_val):
                m3.metric(T[lang]["ml_m_q2"], _fmt_pct(q2_val), delta=T[lang]["ml_q2_ok"] if q2_val > 50 else T[lang]["ml_q2_warn"], help=q2_help)
            else:
                m3.metric(T[lang]["ml_m_q2"], "—", delta=("Q² не вычислен" if lang == "ru" else "Q² not computed"), delta_color="off", help=q2_help)
            acc_cv = res.get("Balanced_Accuracy_CV", res.get("Accuracy_CV"))
            acc_train = res.get("Balanced_Accuracy", res.get("Accuracy"))
            if _is_finite(acc_cv):
                m4.metric(
                    f"{T[lang]['ml_m_acc']} (CV)", _fmt_pct(acc_cv),
                    help=(f"По прогнозам кросс-валидации ({res.get('CV_Scheme', 'CV')}). На обучающей выборке: {_fmt_pct(acc_train)}"
                          if lang == "ru" else
                          f"From cross-validated predictions ({res.get('CV_Scheme', 'CV')}). Training (resubstitution): {_fmt_pct(acc_train)}"),
                )
            else:
                m4.metric(f"{T[lang]['ml_m_acc']} ({'обучение' if lang == 'ru' else 'training'})", _fmt_pct(acc_train))

            tab_names = [T[lang]["ml_tab_scores"], T[lang]["ml_tab_vips"]]
            if is_model_opls:
                tab_names.append(T[lang]["ml_tab_splot"])
            tab_names.extend([
                T[lang]["ml_tab_val"],
                T[lang]["ml_tab_blocks"],
                T[lang]["ml_tab_crosscorr"],
                "🧬 " + ("Расшифровка структур (MMCS)" if lang == "ru" else "Structure Elucidation (MMCS)"),
                "💾 " + ("Экспорт отчетов" if lang == "ru" else "Export Reports"),
            ])

            tabs = st.tabs(tab_names)
            tab_idx = 0
            tab_ml1 = tabs[tab_idx]; tab_idx += 1
            tab_ml2 = tabs[tab_idx]; tab_idx += 1
            tab_splot = tabs[tab_idx] if is_model_opls else None
            if is_model_opls: tab_idx += 1
            tab_ml3 = tabs[tab_idx]; tab_idx += 1
            tab_ml4 = tabs[tab_idx]; tab_idx += 1
            tab_crosscorr = tabs[tab_idx]; tab_idx += 1
            tab_elucid = tabs[tab_idx]; tab_idx += 1
            tab_ml5 = tabs[tab_idx]

            with tab_ml1:
                has_3d = (t3_vals is not None and not is_model_opls)
                if has_3d:
                    scores_mode = st.radio(
                        T[lang]["ml_scores_mode_label"],
                        [T[lang]["ml_scores_2d"], T[lang]["ml_scores_3d"]],
                        horizontal=True,
                        key="radio_scores_2d_3d",
                    )
                else:
                    scores_mode = T[lang]["ml_scores_2d"]

                if scores_mode == T[lang]["ml_scores_3d"] and has_3d:
                    fig_3d = go.Figure()

                    # 3D Эллипсоид Хотеллинга
                    ell_3d_x = res.get("ell_3d_x", res.get("ell_x_3d"))
                    ell_3d_y = res.get("ell_3d_y", res.get("ell_y_3d"))
                    ell_3d_z = res.get("ell_3d_z", res.get("ell_z_3d"))
                    if ell_3d_x is not None and len(ell_3d_x) > 0:
                        fig_3d.add_trace(go.Surface(
                            x=ell_3d_x, y=ell_3d_y, z=ell_3d_z,
                            opacity=0.18,
                            colorscale=[[0, "#8da9c4"], [1, "#8da9c4"]],
                            showscale=False,
                            name=f"{T[lang]['ml_hotelling_name']} (3D)",
                            hoverinfo="skip",
                        ))

                    # 3D маркеры проб
                    fig_3d.add_trace(go.Scatter3d(
                        x=t1_vals, y=t2_vals, z=t3_vals,
                        mode="markers+text",
                        text=sample_ids_curr,
                        textposition="top center",
                        marker=dict(size=7, color=point_colors, line=dict(width=1, color="black"), opacity=0.9),
                        hovertext=[
                            f"<b>{s}</b><br>Class: {c}<br>LV1: {v1:.2f}, LV2: {v2:.2f}, LV3: {v3:.2f}"
                            for s, c, v1, v2, v3 in zip(sample_ids_curr, y_curr, t1_vals, t2_vals, t3_vals)
                        ],
                        hoverinfo="text",
                        name="Samples",
                    ))
                    fig_3d.update_layout(
                        scene=dict(
                            xaxis_title="LV1 (Scores t1)",
                            yaxis_title="LV2 (Scores t2)",
                            zaxis_title="LV3 (Scores t3)",
                        ),
                        height=580,
                        margin=dict(l=10, r=10, t=30, b=10),
                    )
                    st_plotly(fig_3d, filename="ml_scores_3d", lang=lang)

                else:
                    fig_sc = go.Figure()
                    if ell_x is not None and len(ell_x) > 0:
                        fig_sc.add_trace(go.Scatter(
                            x=ell_x, y=ell_y, mode="lines",
                            line=dict(dash="dot", color="#7f7f7f", width=1.5),
                            name=T[lang]["ml_hotelling_name"], hoverinfo="skip",
                        ))
                    custom_axes = res.get("axis_labels")
                    axis_x_lbl = "t_pred (Predictive LV1)" if is_model_opls else (custom_axes[0] if custom_axes else "LV1")
                    axis_y_lbl = "t_ortho (Orthogonal LV1)" if is_model_opls else (custom_axes[1] if custom_axes else "LV2")
                    for c_name in unique_cls:
                        mask = [str(y) == str(c_name) for y in y_curr]
                        s_sub = [s for s, m in zip(sample_ids_curr, mask) if m]
                        t1_sub = [t for t, m in zip(t1_vals, mask) if m]
                        t2_sub = [t for t, m in zip(t2_vals, mask) if m]
                        col = cls_color_map.get(str(c_name), "#7F7F7F")
                        fig_sc.add_trace(go.Scatter(
                            x=t1_sub, y=t2_sub, mode="markers+text",
                            text=s_sub, textposition="top center",
                            marker=dict(size=11, color=col, line=dict(width=1, color="black"), opacity=0.85),
                            name=f"Class {c_name}",
                        ))
                    fig_sc.update_layout(xaxis_title=axis_x_lbl, yaxis_title=axis_y_lbl, plot_bgcolor="white", height=520)
                    st_plotly(fig_sc, filename="ml_scores_2d", lang=lang)

            with tab_ml2:
                if not vip_df.empty:
                    col_vip_ctrl1, col_vip_ctrl2 = st.columns([2, 2])
                    max_vip_avail = len(vip_df)
                    top_n_vip_max = min(50, max_vip_avail)
                    with col_vip_ctrl1:
                        if top_n_vip_max > 2:
                            top_n_vip = st.slider(
                                "Число отображаемых VIP-маркеров:" if lang == "ru" else "Top VIP Markers to Display:",
                                min_value=2,
                                max_value=top_n_vip_max,
                                value=min(15, top_n_vip_max),
                                step=1,
                                key="ml_top_vip_count_slider",
                                help="Ограничение количества дескрипторов на графике VIP (от 2 до максимума)" if lang == "ru" else "Limit number of descriptors on VIP chart (from 2 up to max)",
                            )
                        else:
                            top_n_vip = max_vip_avail
                    with col_vip_ctrl2:
                        st.caption(
                            f"Всего дескрипторов: **{max_vip_avail}** | Отображается топ: **{top_n_vip}** (ограничение снизу: 2, сверху: {top_n_vip_max})"
                            if lang == "ru"
                            else f"Total descriptors: **{max_vip_avail}** | Displaying top: **{top_n_vip}** (bounds: [2, {top_n_vip_max}])"
                        )

                    top_vip = vip_df.head(top_n_vip).copy()
                    fig_vip = px.bar(
                        top_vip, x="VIP", y="Descriptor", orientation="h",
                        color="Block" if "Block" in top_vip.columns else None,
                        text=top_vip["VIP"].apply(lambda v: f"{v:.2f}"),
                    )
                    fig_vip.add_vline(x=1.0, line_dash="dash", line_color="black")
                    fig_vip.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(title="VIP Score"), height=max(420, 24 * len(top_vip) + 100))
                    st_plotly(fig_vip, filename="ml_vip_scores", lang=lang)
                    st_df(vip_df)

                    if CHEMO_PUBCHEM_AVAILABLE and chemo_pubchem is not None:
                        st.markdown("---")
                        st.write(f"#### {T[lang]['ml_pubchem_title']}")
                        st.caption(T[lang]["ml_pubchem_caption"])
                        sparse_df = res.get("Sparse_Loadings_df", res.get("Biomarkers_df", pd.DataFrame()))
                        target_bm = sparse_df[sparse_df["Is_Selected"]].copy() if (curr_model_type == "Sparse PLS-DA (sPLS-DA)" and not sparse_df.empty and "Is_Selected" in sparse_df.columns) else (vip_df.head(20).copy() if not vip_df.empty else pd.DataFrame())
                        if not target_bm.empty:
                            if st.button(T[lang]["ml_pubchem_btn"], key="btn_annot_biomarkers_pubchem"):
                                with st.spinner(T[lang]["ml_pubchem_spinner"]):
                                    desc_col = "Descriptor" if "Descriptor" in target_bm.columns else target_bm.columns[0]
                                    raw_formulas = target_bm[desc_col].dropna().astype(str).tolist()
                                    annotated_bm = chemo_pubchem.annotate_formula_table(raw_formulas, max_top=15)
                                    st.session_state["annotated_biomarkers"] = annotated_bm

                            annot_saved = st.session_state.get("annotated_biomarkers")
                            if annot_saved is not None and not annot_saved.empty:
                                st_df(
                                    annot_saved,
                                    column_config={
                                        "PubChem_URL": st.column_config.LinkColumn("PubChem", display_text="Open CID"),
                                        "ChEMBL_URL": st.column_config.LinkColumn("ChEMBL", display_text="Search"),
                                        "HMDB_URL": st.column_config.LinkColumn("HMDB", display_text="Metabolites"),
                                    }
                                )
                                st.download_button(
                                    label=T[lang]["ml_pubchem_dl_btn"],
                                    data=annot_saved.to_csv(index=False).encode("utf-8"),
                                    file_name="ChemoSuite_Biomarkers_PubChem.csv",
                                    mime="text/csv",
                                    key="dl_annot_biomarkers_csv",
                                )

                                with st.expander(T[lang]["pubchem_inspect_expander"], expanded=True):
                                    bm_cols = st.columns(3)
                                    for b_idx, (_, b_row) in enumerate(annot_saved.head(6).iterrows()):
                                        with bm_cols[b_idx % 3]:
                                            with st.container(border=True):
                                                b_img = b_row.get("Image_URL")
                                                if b_img:
                                                    st.image(b_img, caption=f"2D: {b_row['Compound_Name']}", width="stretch")
                                                else:
                                                    st.info(f"Formula: {b_row['Formula']}")
                                                st.markdown(f"**{b_row['Formula']}**")
                                                st.caption(f"{b_row['Chemical_Class']}")
                                                if pd.notna(b_row.get("CID")) and b_row.get("CID"):
                                                    st.link_button(f"{T[lang]['pubchem_link_btn']} #{int(b_row['CID'])}", b_row["PubChem_URL"])

            if is_model_opls and tab_splot is not None:
                with tab_splot:
                    s_df = res.get("S_Plot_df", pd.DataFrame())
                    if not s_df.empty:
                        fig_s = px.scatter(
                            s_df, x="p1_cov", y="p_corr", color="Block", size="VIP", hover_name="Descriptor",
                            labels={"p1_cov": "Covariance p[1]", "p_corr": "Correlation p(corr)[1]"},
                        )
                        fig_s.add_hline(y=0.0, line_dash="dash", line_color="#bfbfbf")
                        fig_s.add_vline(x=0.0, line_dash="dash", line_color="#bfbfbf")
                        st_plotly(fig_s, filename="ml_s_plot", lang=lang)
                        st_df(s_df)

            with tab_ml3:
                c_v1, c_v2 = st.columns(2)
                with c_v1:
                    cls_labels = [str(c) for c in res.get("classes", unique_cls)]
                    cm_cv = res.get("Confusion_Matrix_CV")
                    show_cv_cm = cm_cv is not None
                    cm_mat = cm_cv if show_cv_cm else res.get("Confusion_Matrix", np.zeros((2, 2)))
                    st.caption(
                        (f"Матрица ошибок по прогнозам кросс-валидации ({res.get('CV_Scheme', 'CV')})" if show_cv_cm else "Матрица ошибок на обучающей выборке")
                        if lang == "ru" else
                        (f"Confusion matrix from cross-validated predictions ({res.get('CV_Scheme', 'CV')})" if show_cv_cm else "Training (resubstitution) confusion matrix")
                    )
                    fig_cm = px.imshow(cm_mat, text_auto=True, x=cls_labels, y=cls_labels, color_continuous_scale="Blues")
                    st_plotly(fig_cm, filename="ml_confusion_matrix", lang=lang)

                    train_lbl = "обучение" if lang == "ru" else "training"
                    if not res.get("is_multiclass", False):
                        st.markdown(
                            f"""
                            * **{T[lang]['ml_sens_label']}** `{_fmt_pct(res.get('Sensitivity'))}` ({train_lbl})
                            * **{T[lang]['ml_spec_label']}** `{_fmt_pct(res.get('Specificity'))}` ({train_lbl})
                            * **{T[lang]['ml_bal_acc_label']}** `{_fmt_pct(res.get('Balanced_Accuracy'))}` ({train_lbl}) / `{_fmt_pct(res.get('Balanced_Accuracy_CV'))}` (CV)
                            """
                        )
                    else:
                        st.markdown(
                            f"""
                            * **{T[lang]['ml_mode_multiclass'].format(n=len(cls_labels))}**
                            * **{T[lang]['ml_bal_acc_label']}** `{_fmt_pct(res.get('Balanced_Accuracy'))}` ({train_lbl}) / `{_fmt_pct(res.get('Balanced_Accuracy_CV'))}` (CV)
                            * **{T[lang]['ml_acc_label']}** `{_fmt_pct(res.get('Accuracy'))}` ({train_lbl}) / `{_fmt_pct(res.get('Accuracy_CV'))}` (CV)
                            """
                        )

                with c_v2:
                    if perm_res is not None:
                        fig_perm = go.Figure(data=[go.Histogram(x=perm_res["perm_q2"], marker_color="#8da9c4")])
                        fig_perm.add_vline(x=perm_res["q2_orig"], line_dash="dash", line_color="#d62728")
                        st_plotly(fig_perm, filename="ml_permutation_test", lang=lang)
                        p_perm = perm_res.get("p_val_q2")
                        st.write(f"Empirical p-value = **{p_perm:.4f}**" if _is_finite(p_perm) else "Empirical p-value = **—**")
                    else:
                        st.info(
                            (f"Q² рассчитан кросс-валидацией ({res.get('CV_Scheme', 'CV')}); предобработка обучается внутри каждого фолда."
                             if lang == "ru" else
                             f"Q² computed by cross-validation ({res.get('CV_Scheme', 'CV')}); preprocessing is fitted inside each fold.")
                        )

            with tab_ml4:
                block_contribs = res.get("Block_Contributions", {})
                if block_contribs:
                    fig_donut = go.Figure(data=[go.Pie(labels=list(block_contribs.keys()), values=list(block_contribs.values()), hole=0.45)])
                    fig_donut.update_layout(height=420)
                    st_plotly(fig_donut, filename="ml_block_contributions", lang=lang)
                else:
                    st.info("Вклад блоков не определен для данной модели." if lang == "ru" else "Block contributions are not defined for this model.")
                block_summary = res.get("Block_Summary_df")
                if isinstance(block_summary, pd.DataFrame) and not block_summary.empty:
                    st.write("#### " + ("Сводка по аналитическим блокам" if lang == "ru" else "Analytical block summary"))
                    st_df(block_summary)

            with tab_crosscorr:
                st.write(f"### {T[lang]['ml_crosscorr_title']}")
                st.caption(T[lang]['ml_crosscorr_subtitle'])

                if not CROSS_CORR_AVAILABLE or cross_correlation is None:
                    st.error("⚠️ Модуль `cross_correlation.py` не доступен." if lang == "ru" else "⚠️ `cross_correlation.py` is not available.")
                else:
                    corr_mode = st.radio(
                        T[lang]["ml_crosscorr_mode_select"],
                        [T[lang]["ml_crosscorr_mode_pairs"], T[lang]["ml_crosscorr_mode_global"]],
                        horizontal=True,
                        key="radio_crosscorr_mode",
                    )

                    col_cm1, col_cm2 = st.columns([2, 2])
                    with col_cm1:
                        corr_method = st.selectbox(
                            T[lang]["ml_crosscorr_method"],
                            ["pearson", "spearman"],
                            index=0,
                            key="select_crosscorr_method",
                        )
                    with col_cm2:
                        min_r_thresh = st.slider(
                            T[lang]["ml_crosscorr_threshold"],
                            min_value=0.3,
                            max_value=0.95,
                            value=0.6,
                            step=0.05,
                            key="slider_crosscorr_thresh",
                        )

                    # Расчет межблочных корреляций
                    with st.spinner("Расчет кросс-модальных корреляций..." if lang == "ru" else "Computing cross-omics correlations..."):
                        cc_results = cross_correlation.compute_multiblock_cross_correlation(
                            edited_df,
                            sample_id_col="Sample_ID",
                            target_col="Class_Target",
                            method=corr_method,
                        )

                    full_corr_df = cc_results["correlation_matrix"]
                    block_mapping = cc_results["block_mapping"]
                    top_cross_df = cc_results["top_cross_correlations"]

                    # Список доступных блоков
                    avail_blocks = sorted(list(set(b for b in block_mapping.values() if b != "Other")))
                    if len(avail_blocks) < 2:
                        avail_blocks = sorted(list(set(block_mapping.values())))

                    if corr_mode == T[lang]["ml_crosscorr_mode_pairs"]:
                        if len(avail_blocks) < 2:
                            st.warning(T[lang]["ml_crosscorr_no_data"])
                        else:
                            col_b1, col_b2 = st.columns(2)
                            with col_b1:
                                block_a_sel = st.selectbox(
                                    T[lang]["ml_crosscorr_block_a"],
                                    avail_blocks,
                                    index=0,
                                    key="sel_block_a",
                                )
                            with col_b2:
                                default_b_idx = 1 if len(avail_blocks) > 1 else 0
                                block_b_sel = st.selectbox(
                                    T[lang]["ml_crosscorr_block_b"],
                                    avail_blocks,
                                    index=default_b_idx,
                                    key="sel_block_b",
                                )

                            feats_a = [f for f, b in block_mapping.items() if b == block_a_sel and f in edited_df.columns]
                            feats_b = [f for f, b in block_mapping.items() if b == block_b_sel and f in edited_df.columns]

                            if not feats_a or not feats_b:
                                st.warning(T[lang]["ml_crosscorr_no_data"])
                            else:
                                mat_a = edited_df[feats_a].apply(pd.to_numeric, errors="coerce").values.astype(float)
                                mat_b = edited_df[feats_b].apply(pd.to_numeric, errors="coerce").values.astype(float)
                                phi_2d = cross_correlation.compute_heterospectral_2d_correlation(mat_a, mat_b, scale=True)
                                st.caption(
                                    "Нормированный синхронный спектр = коэффициенты корреляции Пирсона r между дескрипторами блоков."
                                    if lang == "ru" else
                                    "Normalised synchronous spectrum = Pearson correlation r between block descriptors."
                                )

                                fig_2d = px.imshow(
                                    phi_2d,
                                    x=feats_b,
                                    y=feats_a,
                                    color_continuous_scale="RdBu_r",
                                    zmin=-1.0,
                                    zmax=1.0,
                                    labels=dict(x=f"{block_b_sel} Features", y=f"{block_a_sel} Features", color="r"),
                                    title=f"2D Heterospectral Matrix: {block_a_sel} (Y) ⨂ {block_b_sel} (X)",
                                )
                                fig_2d.update_layout(
                                    height=540,
                                    margin=dict(l=60, r=40, t=50, b=60),
                                    xaxis=dict(tickangle=-45),
                                )
                                st_plotly(fig_2d)

                                show_async = st.checkbox(
                                    "Показать асинхронный спектр Нода (порядок строк = порядок возмущения)"
                                    if lang == "ru" else
                                    "Show Noda asynchronous spectrum (row order = perturbation order)",
                                    value=False,
                                    key="chk_2dcos_async",
                                )
                                if show_async:
                                    st.caption(
                                        "Асинхронный спектр Ψ = Yₐᵀ N Y_b /(m−1) (N — матрица Гильберта–Нода) имеет смысл только если "
                                        "образцы упорядочены по внешнему возмущению (время, температура, расстояние от источника). "
                                        "Переменные автошкалированы."
                                        if lang == "ru" else
                                        "The asynchronous spectrum Ψ = Y_aᵀ N Y_b /(m−1) (N = Hilbert–Noda matrix) is meaningful only if "
                                        "samples are ordered along an external perturbation (time, temperature, distance). Variables are autoscaled."
                                    )
                                    def _autoscale(m):
                                        s = np.nanstd(m, axis=0, ddof=1)
                                        s = np.where(s > 0, s, np.nan)
                                        return (m - np.nanmean(m, axis=0)) / s
                                    za, zb = _autoscale(mat_a), _autoscale(mat_b)
                                    if np.isnan(za).any() or np.isnan(zb).any():
                                        st.warning(
                                            "Асинхронный спектр не рассчитан: пропуски или константные дескрипторы в выбранных блоках."
                                            if lang == "ru" else
                                            "Asynchronous spectrum not computed: missing values or constant descriptors in the selected blocks."
                                        )
                                    else:
                                        spec_2d = cross_correlation.compute_2d_correlation_spectra(za, zb)
                                        psi = spec_2d["asynchronous"]
                                        lim = float(np.nanmax(np.abs(psi))) if psi.size else 1.0
                                        fig_async = px.imshow(
                                            psi, x=feats_b, y=feats_a, color_continuous_scale="RdBu_r",
                                            zmin=-lim, zmax=lim,
                                            labels=dict(x=f"{block_b_sel} Features", y=f"{block_a_sel} Features", color="Ψ"),
                                            title=f"Asynchronous 2D-COS (Noda): {block_a_sel} ⨂ {block_b_sel}",
                                        )
                                        fig_async.update_layout(height=540, margin=dict(l=60, r=40, t=50, b=60), xaxis=dict(tickangle=-45))
                                        st_plotly(fig_async)

                    else:
                        # Глобальная мультиблочная матрица
                        fig_global = px.imshow(
                            full_corr_df,
                            color_continuous_scale="RdBu_r",
                            zmin=-1.0,
                            zmax=1.0,
                            title="Global Multimodal Cross-Correlation Matrix",
                        )
                        fig_global.update_layout(height=650, margin=dict(l=60, r=40, t=50, b=60))
                        st_plotly(fig_global)

                    # Таблица топ межблочных корреляций
                    st.write(f"#### {T[lang]['ml_crosscorr_top_pairs_title']}")
                    st.caption(
                        f"Significant = q < {cc_results.get('fdr_alpha', 0.05)} (Бенджамини–Хохберг FDR по {cc_results.get('n_tests', 0)} парам признаков)."
                        if lang == "ru" else
                        f"Significant = q < {cc_results.get('fdr_alpha', 0.05)} (Benjamini–Hochberg FDR over {cc_results.get('n_tests', 0)} feature pairs)."
                    )
                    if not top_cross_df.empty:
                        filtered_top = top_cross_df[top_cross_df["Abs_Correlation"] >= min_r_thresh].copy()
                        if filtered_top.empty:
                            st.info(f"Нет межблочных пар с |r| >= {min_r_thresh}. Попробуйте снизить порог." if lang == "ru" else f"No inter-block pairs with |r| >= {min_r_thresh}. Try lowering the threshold.")
                        else:
                            st_df(filtered_top, height=260)

                            col_dl1, col_dl2 = st.columns(2)
                            with col_dl1:
                                csv_top = filtered_top.to_csv(index=False).encode("utf-8-sig")
                                st.download_button(
                                    label=T[lang]["ml_crosscorr_dl_top"],
                                    data=csv_top,
                                    file_name=f"ChemoSuite_Top_Cross_Correlations_{corr_method}.csv",
                                    mime="text/csv",
                                    key="btn_dl_top_cross",
                                )
                            with col_dl2:
                                nodes_df, edges_df = cross_correlation.build_correlation_network_edges(
                                    full_corr_df, block_mapping, threshold=min_r_thresh, cross_block_only=True
                                )
                                csv_edges = edges_df.to_csv(index=False).encode("utf-8-sig")
                                st.download_button(
                                    label=T[lang]["ml_crosscorr_dl_edges"],
                                    data=csv_edges,
                                    file_name=f"ChemoSuite_Network_Edges_{corr_method}_thresh{min_r_thresh}.csv",
                                    mime="text/csv",
                                    key="btn_dl_edges_cross",
                                )
                    else:
                        st.info("Межблочных взаимосвязей с |r| >= 0.5 не обнаружено." if lang == "ru" else "No inter-block correlations with |r| >= 0.5 found.")

            # Таб 6: Экспорт

            with tab_elucid:
                st.write("### 🧬 " + ("Кросс-модальная расшифровка химических структур (MMCS Engine)" if lang == "ru" else "Cross-Modal Chemical Structure Elucidation Engine"))
                st.caption(
                    "Интегральный перекрестный синтез брутто-формул (FT-ICR MS), ИК-полос (FTIR), распределения углерода (13C-NMR) и элементной стехиометрии (CHNS-O)."
                    if lang == "ru" else
                    "Cross-modal concordance evaluation connecting MS formulas, FTIR functional groups, 13C-NMR carbon types, and bulk stoichiometry."
                )
                if STRUCTURE_ELUCIDATION_AVAILABLE and structure_elucidation is not None:
                    _render_structure_elucidation(lang)
                else:
                    st.warning(
                        "⚠️ Модуль `structure_elucidation.py` недоступен." if lang == "ru" else
                        "⚠️ `structure_elucidation.py` module is not available."
                    )

            with tab_ml5:
                st.write("### 📥 Выгрузка аналитических отчетов" if lang == "ru" else "### 📥 Download Analytical Reports")

                # Комплексные аналитические паспорта
                st.markdown(
                    f'<div class="nordic-card" style="border-left: 4px solid var(--nl-brand-blue); margin-bottom: 16px;">'
                    f'<h4 style="margin: 0 0 6px 0; color: var(--nl-text-primary); font-size: 15px;">{T[lang]["ml_dl_html_passport_btn"]} & {T[lang]["ml_dl_passport_btn"]}</h4>'
                    f'<p style="margin: 0; color: var(--nl-text-muted); font-size: 13px;">{T[lang]["ml_html_passport_desc"]}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                col_rep_lang, _ = st.columns([2, 2])
                with col_rep_lang:
                    report_lang_choice = st.radio(
                        T[lang]["ml_report_lang_label"],
                        ["English (EN)", "Русский (RU)"],
                        index=0 if lang == "en" else 1,
                        horizontal=True,
                        key="report_lang_selector"
                    )
                    rep_lang = "en" if "EN" in report_lang_choice else "ru"

                if REPORT_GEN_AVAILABLE and report_generator is not None:
                    try:
                        # 1. Генерация Excel паспорта
                        passport_bytes = report_generator.generate_excel_passport(
                            edited_df,
                            model_results=res,
                            metadata={
                                "project_name": st.session_state.get("fused_source", "ChemoSuite Session"),
                                "operator": "ChemoSuite Unified Analytical Engine",
                            },
                            lang=rep_lang,
                            permutation_results=st.session_state.get("perm_results"),
                        )
                        rep_suffix = "EN" if rep_lang == "en" else "RU"

                        # 2. Генерация интерактивного HTML экологического паспорта
                        passport_html = report_generator.generate_ecological_passport_html(
                            edited_df,
                            model_results=res,
                            metadata={
                                "project_name": st.session_state.get("fused_source", "ChemoSuite Session"),
                                "operator": "ChemoSuite Unified Analytical Engine",
                            },
                            lang=rep_lang,
                            permutation_results=st.session_state.get("perm_results"),
                        )

                        col_btn_html, col_btn_xlsx = st.columns(2)
                        with col_btn_html:
                            st.download_button(
                                label=T[lang]["ml_dl_html_passport_btn"],
                                data=passport_html.encode("utf-8"),
                                file_name=f"ChemoSuite_Ecological_Passport_{curr_model_type}_{rep_suffix}.html",
                                mime="text/html",
                                type="primary",
                                key="dl_passport_html_btn",
                            )
                        with col_btn_xlsx:
                            st.download_button(
                                label=T[lang]["ml_dl_passport_btn"],
                                data=passport_bytes,
                                file_name=f"ChemoSuite_Analytical_Passport_{curr_model_type}_{rep_suffix}.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                key="dl_passport_xlsx_btn",
                            )

                        # Интерактивный предпросмотр в Streamlit
                        with st.expander(T[lang]["ml_preview_passport_expander"], expanded=False):
                            import streamlit.components.v1 as components
                            components.html(passport_html, height=750, scrolling=True)

                    except Exception as err:
                        st.error(f"Ошибка формирования паспорта: {err}" if lang == "ru" else f"Passport generation error: {err}")
                else:
                    st.warning("Модуль `report_generator.py` или библиотека `openpyxl` недоступны." if lang == "ru" else "`report_generator.py` or `openpyxl` library is unavailable.")

                st.markdown("---")
                st.write("#### 📄 Табличные выгрузки отдельных компонентов" if lang == "ru" else "#### 📄 Individual Component Exports")
                c_dl1, c_dl2 = st.columns(2)
                with c_dl1:
                    st.download_button(
                        label="📥 Скачать объединенную матрицу признаков (CSV)" if lang == "ru" else "📥 Download Fused Feature Matrix (CSV)",
                        data=edited_df.to_csv(index=False).encode("utf-8"),
                        file_name="ChemoSuite_Fused_Matrix.csv",
                        mime="text/csv",
                        key="dl_fused_csv_main_btn",
                    )
                with c_dl2:
                    st.download_button(
                        label=T[lang]["ml_dl_vip_btn"],
                        data=vip_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"ChemoSuite_{curr_model_type}_Biomarkers.csv",
                        mime="text/csv",
                        key="dl_pls_vip_csv_main_btn",
                    )
# ==============================================================================
# МОДУЛЬ 4: КОЛЕБАТЕЛЬНАЯ СПЕКТРОСКОПИЯ (ATR-FTIR & RAMAN)
# ==============================================================================
