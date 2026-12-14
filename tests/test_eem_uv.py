"""
tests/test_eem_uv.py — Модульные тесты оптической спектроскопии (eem_core.py).
"""
import numpy as np
import pandas as pd
import pytest

import eem_core


def test_eem_parsing_and_orientation():
    """Тест парсинга EEM матрицы и автоматической ориентации осей (Em — строки, Ex — столбцы)."""
    ex_vals = np.array([250, 300, 350, 400])
    em_vals = np.array([300, 350, 400, 450, 500])
    raw_data = np.random.uniform(10, 100, (len(em_vals), len(ex_vals)))

    df_eem = pd.DataFrame(raw_data, index=em_vals, columns=ex_vals)
    df_eem.index.name = "Em"

    sample = eem_core.parse_eem_dataframe(df_eem, sample_id="Test_Sample")
    assert sample.sample_id == "Test_Sample"
    assert len(sample.ex) == len(ex_vals)
    assert len(sample.em) == len(em_vals)
    assert sample.data.shape == (len(em_vals), len(ex_vals))


def test_eem_scatter_removal():
    """Тест удаления рэлеевского рассеяния 1-го и 2-го порядков."""
    ex_vals = np.arange(250, 400, 20)
    em_vals = np.arange(250, 550, 10)
    EX, EM = np.meshgrid(ex_vals, em_vals)

    # Искусственное рэлеевское рассеяние
    data = 100.0 + 5000.0 * np.exp(-0.5 * ((EM - EX) / 8.0) ** 2)

    cleaned = eem_core.remove_scatter_bands(data, ex_vals, em_vals, delta_rayleigh1=15.0, delta_rayleigh2=15.0)
    assert cleaned.shape == data.shape
    # В зоне пика рассеяния значение должно существенно снизиться за счет интерполяции
    rayleigh_zone = (EM >= EX - 10) & (EM <= EX + 10)
    assert np.mean(cleaned[rayleigh_zone]) < np.mean(data[rayleigh_zone])


def test_eem_spectral_indices():
    """Тест расчета оптических индексов флуоресценции (FI, HIX)."""
    ex_vals = np.arange(250, 450, 5)
    em_vals = np.arange(300, 600, 5)
    # Создаем флуоресцентную матрицу с максимумом при Ex 370, Em 450
    EM, EX = np.meshgrid(em_vals, ex_vals, indexing="ij")
    data = 1000.0 * np.exp(-0.5 * (((EX - 370) / 30) ** 2 + ((EM - 450) / 40) ** 2))

    sample = eem_core.EEMSample(sample_id="Index_Test", ex=ex_vals, em=em_vals, data=data)
    indices = eem_core.calculate_spectral_indices(sample)

    assert "FI" in indices
    assert "HIX" in indices
    assert not np.isnan(indices["FI"])
    assert not np.isnan(indices["HIX"])
    assert indices["FI"] > 0
    assert indices["HIX"] > 0


def test_uv_vis_indices_and_derivatives():
    """Тест расчета дескрипторов УФ-Вид, производных и уравнения Перминовой."""
    wl = np.linspace(200, 700, 501)
    # Экспоненциальный спад + гауссово плечо лигнина при 280 нм
    a_exp = 0.6 * np.exp(-0.015 * (wl - 254.0))
    a_lignin = 0.08 * np.exp(-0.5 * ((wl - 280.0) / 10.0) ** 2)
    absorbance = a_exp + a_lignin

    sample = eem_core.UVVisSample(sample_id="UV_Test", wl=wl, absorbance=absorbance, doc=5.0)

    # 1. Расчет оптических индексов
    indices = eem_core.calculate_uv_vis_indices(sample, doc=5.0, pathlength_cm=1.0)
    assert "A254" in indices
    assert "A280" in indices
    assert "E2_E3" in indices
    assert "S_R" in indices
    assert "Mw_est" in indices
    assert "SUVA254" in indices
    assert not np.isnan(indices["A254"])
    assert not np.isnan(indices["E2_E3"])
    assert not np.isnan(indices["Mw_est"])

    # 2. Эмпирическая оценка Mw = 3450 - 390 * E2/E3 (калибровка не подтверждена): без «зажима»,
    #    вне области применимости (E2/E3 > MW_UV_E2E3_RANGE[1]) - NaN
    e2_e3 = indices["E2_E3"]
    assert e2_e3 <= eem_core.MW_UV_E2E3_RANGE[1]
    expected_mw = 3450.0 - 390.0 * e2_e3
    assert np.isclose(indices["Mw_est"], expected_mw, atol=2.0)

    # 3. Производная спектроскопия (Савицкий — Голей)
    derivs = eem_core.compute_uv_derivatives(wl, absorbance)
    assert "d1_a" in derivs
    assert "d2_a" in derivs
    assert "lignin_min_wl" in derivs
    assert "lignin_d2_val" in derivs
    # Минимум второй производной должен лежать в районе 280 нм
    assert 270.0 <= derivs["lignin_min_wl"] <= 290.0
    assert derivs["lignin_d2_val"] < 0.0


def test_inner_filter_effect_correction():
    """Тест коррекции эффекта внутреннего фильтра (IFE) для EEM."""
    ex = np.array([250.0, 300.0, 350.0])
    em = np.array([350.0, 400.0, 450.0])
    eem_data = np.ones((len(em), len(ex))) * 100.0

    uv_wl = np.linspace(200, 500, 301)
    uv_abs = np.linspace(0.5, 0.1, 301)  # поглощение убывает с длиной волны

    eem_corr, cf_matrix, warning = eem_core.correct_inner_filter_effect(
        eem=eem_data, ex=ex, em=em, uv_wl=uv_wl, uv_a=uv_abs, pathlength_cm=1.0
    )

    # Скорректированная флуоресценция должна быть строго больше наблюдаемой (F_corr > F_obs)
    assert np.all(eem_corr >= eem_data)
    assert warning is None
    assert cf_matrix.shape == eem_data.shape


def test_link_uv_vis_to_eem():
    """Тест связывания спектров УФ-Вид с матрицами EEM."""
    ex = np.array([250.0, 300.0])
    em = np.array([350.0, 400.0])
    eem_sample = eem_core.EEMSample(sample_id="Sample_01", ex=ex, em=em, data=np.ones((2, 2)))

    uv_wl = np.linspace(200, 500, 301)
    uv_abs = 0.5 * np.exp(-0.01 * (uv_wl - 200))
    uv_sample = eem_core.UVVisSample(sample_id="Sample_01_uv", wl=uv_wl, absorbance=uv_abs, doc=4.0)

    logs = eem_core.link_uv_vis_to_eem([eem_sample], [uv_sample], doc_map={"Sample_01": 4.0}, apply_ife=True)

    assert len(logs) == 1
    assert eem_sample.a254 is not None
    assert eem_sample.doc == 4.0
    assert logs[0]["IFE_Applied"] is True
    corrected = eem_sample.data.copy()
    eem_core.link_uv_vis_to_eem([eem_sample], [uv_sample], apply_ife=True)
    np.testing.assert_allclose(eem_sample.data, corrected)
    np.testing.assert_array_equal(eem_sample.raw_data, np.ones((2, 2)))


def test_link_uv_does_not_match_other_sample_with_same_prefix():
    eem = eem_core.EEMSample(sample_id="Baikal_01", ex=np.array([250.]), em=np.array([350.]), data=np.ones((1, 1)))
    uv = eem_core.UVVisSample(sample_id="Baikal_02_uv", wl=np.array([200., 400.]), absorbance=np.array([0.2, 0.1]))
    assert eem_core.link_uv_vis_to_eem([eem], [uv]) == []


def test_corcondia_and_split_half_analysis():
    """Тест расчета Core Consistency Diagnostic (CORCONDIA) и Split-Half валидации PARAFAC."""
    samples = eem_core.generate_synthetic_chemometrics_dataset(n_samples=6)
    tensor, ref_em, ref_ex, names = eem_core.build_eem_tensor(samples)

    # 1. PARAFAC и CORCONDIA
    res = eem_core.fit_parafac(tensor, n_components=3, random_state=42)
    assert "corcondia" in res
    assert isinstance(res["corcondia"], float)
    assert 0.0 <= res["corcondia"] <= 100.0

    # 2. Split-Half валидация
    split_res = eem_core.split_half_analysis(tensor, n_components=3, random_state=42)
    assert split_res["can_split"] is True
    assert "tcc_em" in split_res
    assert "tcc_ex" in split_res
    assert len(split_res["tcc_em"]) == 3
    assert len(split_res["tcc_ex"]) == 3
    assert isinstance(split_res["mean_tcc"], float)
    assert 0.0 <= split_res["mean_tcc"] <= 1.0


def test_openfluor_matching():
    """Тест сравнения извлеченных PARAFAC компонент с библиотекой OpenFluor."""
    samples = eem_core.generate_synthetic_chemometrics_dataset(n_samples=5)
    tensor, ref_em, ref_ex, names = eem_core.build_eem_tensor(samples)
    res = eem_core.fit_parafac(tensor, n_components=3, random_state=42)

    matches_df = eem_core.match_parafac_to_openfluor(
        em_profiles=res["em_profiles"],
        ex_profiles=res["ex_profiles"],
        em_ax=ref_em,
        ex_ax=ref_ex,
        threshold_tcc=0.80,
        lang="ru",
    )

    assert not matches_df.empty
    assert len(matches_df) == 3
    assert "Component" in matches_df.columns
    assert "Best_Match_ID" in matches_df.columns
    assert "TCC_Mean" in matches_df.columns
    # Синтетический датасет сгенерирован на основе канонических флуорофоров, сходство должно быть высоким
    assert any(matches_df["TCC_Mean"] >= 0.85)


def test_synthetic_benchmark_parafac_readiness():
    """Тест готовности синтетического бенчмарка для построения 3D тензора PARAFAC."""
    synth_samples = eem_core.generate_synthetic_chemometrics_dataset(n_samples=10)
    assert len(synth_samples) == 10
    sample_ids = [s.sample_id for s in synth_samples]
    assert len(set(sample_ids)) == 10

    # Проверяем построение 3D тензора
    tensor, ref_em, ref_ex, names = eem_core.build_eem_tensor(synth_samples)
    assert tensor.ndim == 3
    assert tensor.shape[0] == 10
    assert len(names) == 10

    # Проверяем факторизацию PARAFAC (R=3)
    res = eem_core.fit_parafac(tensor, n_components=3, random_state=42)
    assert res["explained_variance"] > 90.0
    assert res["corcondia"] > 70.0
    assert res["scores"].shape == (10, 3)


def test_synthetic_uv_vis_dataset():
    """Тест генерации согласованного набора 1D-спектров УФ-Вид для синтетического бенчмарка."""
    eem_samples = eem_core.generate_synthetic_chemometrics_dataset(n_samples=10)
    uv_samples = eem_core.generate_synthetic_uv_vis_dataset(eem_samples=eem_samples)

    assert len(uv_samples) == 10
    eem_names = [s.sample_id for s in eem_samples]
    uv_names = [u.sample_id for u in uv_samples]
    assert eem_names == uv_names

    # Проверяем структуру спектра и индексы
    for u in uv_samples:
        assert len(u.wl) == 501
        assert len(u.absorbance) == 501
        assert u.doc is not None
        assert u.doc > 0
        indices = eem_core.calculate_uv_vis_indices(u)
        assert indices["A254"] > 0
        assert indices["SUVA254"] > 0
        assert not np.isnan(indices["E2_E3"])

    # Лигнин должен иметь более высокий SUVA254 и более низкий E2/E3 (высокий Mw)
    lignin_u = next(u for u in uv_samples if "Lignin" in u.sample_id)
    baikal_u = next(u for u in uv_samples if "Baikal" in u.sample_id)
    ind_lig = eem_core.calculate_uv_vis_indices(lignin_u)
    ind_bai = eem_core.calculate_uv_vis_indices(baikal_u)

    assert ind_lig["SUVA254"] > ind_bai["SUVA254"]
    assert ind_lig["E2_E3"] < ind_bai["E2_E3"]
    # Mw_est лигнина в области калибровки; для байкальской воды E2/E3 может выходить за ее пределы
    # (тогда Mw_est = NaN, а не фиксированные 400 Да)
    assert np.isfinite(ind_lig["Mw_est"])
    assert np.isnan(ind_bai["Mw_est"]) or ind_lig["Mw_est"] > ind_bai["Mw_est"]



