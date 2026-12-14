"""
tests/test_chemo_ml.py — Модульные тесты хемометрического ядра (chemo_ml.py).
"""
import numpy as np
import pandas as pd
import pytest

import chemo_ml


def test_classify_feature_blocks():
    """Тест автоматической классификации признаков по аналитическим блокам."""
    cols = ["VK_1", "VK_20", "AI", "DBE", "FI", "HIX", "C1_Fulvic", "A254", "E2_E3", "Mw_est", "FTIR_Lignin_Idx", "Random_Col"]
    mapping = chemo_ml.classify_feature_blocks(cols)

    assert mapping["VK_1"] == "FT-ICR MS"
    assert mapping["AI"] == "FT-ICR MS"
    assert mapping["FI"] == "EEM-PARAFAC"
    assert mapping["C1_Fulvic"] == "EEM-PARAFAC"
    assert mapping["A254"] == "UV-Vis"
    assert mapping["Mw_est"] == "UV-Vis"
    assert mapping["FTIR_Lignin_Idx"] == "FTIR"
    assert mapping["Random_Col"] == "Other"


def test_explicit_modality_prefix_takes_priority_over_generic_names():
    mapping = chemo_ml.classify_feature_blocks(["FTIR_AI", "NMR_aromaticity", "Elem_NOSC", "IRMS_d13c", "EEM_C1"])
    assert mapping == {"FTIR_AI": "FTIR", "NMR_aromaticity": "NMR", "Elem_NOSC": "Elemental", "IRMS_d13c": "IRMS", "EEM_C1": "EEM-PARAFAC"}


def test_merge_feature_blocks():
    """Тест слияния таблиц признаков с нечетким сопоставлением Sample_ID."""
    df_ft = pd.DataFrame({"Sample_ID": ["Sample_1.csv", "Sample_2.csv"], "VK_5": [12.5, 3.2]})
    df_eem = pd.DataFrame({"Sample_ID": ["sample_1", "sample_2"], "HIX": [15.2, 2.1]})
    df_uv = pd.DataFrame({"Sample_ID": ["Sample_1", "Sample_2"], "E2_E3": [2.8, 6.1]})

    merged = chemo_ml.merge_feature_blocks(df_ft, df_eem, df_uv)

    assert len(merged) == 2
    assert "VK_5" in merged.columns
    assert "HIX" in merged.columns
    assert "E2_E3" in merged.columns


def test_merge_rejects_duplicate_normalized_ids():
    df = pd.DataFrame({"Sample_ID": ["Sample_1.csv", "sample_1"], "VK_5": [1, 2]})
    with pytest.raises(ValueError, match="Duplicate"):
        chemo_ml.merge_feature_blocks(df)


def test_prepare_fused_features_low_and_mid():
    """Тест стратегий Low-Level и Mid-Level Data Fusion с обработкой пропусков."""
    df, _ = chemo_ml.generate_multimodal_benchmark()
    X_df = df.drop(columns=["Sample_ID"])

    # Добавим искусственный NaN, чтобы проверить устойчивость к пропускам
    X_df.iloc[0, 2] = np.nan

    # 1. Low-Level Fusion
    X_low, names_low, blocks_low = chemo_ml.prepare_fused_features(X_df, strategy="low_level", block_scaling=True)
    assert not np.isnan(X_low).any()
    assert X_low.shape[1] == len(names_low)

    # 2. Mid-Level Fusion (PCA сжатие FT-ICR)
    X_mid, names_mid, blocks_mid = chemo_ml.prepare_fused_features(X_df, strategy="mid_level", n_mid_components=3)
    assert not np.isnan(X_mid).any()
    assert "FTICR_PC1" in names_mid
    assert "FTICR_PC2" in names_mid
    assert "FTICR_PC3" in names_mid


def test_fold_preprocessing_fits_only_training_data():
    train = pd.DataFrame({"VK_1": [1., 2., 3.], "VK_2": [2., 4., 6.], "VK_3": [3., 5., 7.], "FI": [1., 2., 3.]})
    test = pd.DataFrame({"VK_1": [1000.], "VK_2": [4000.], "VK_3": [9000.], "FI": [100.]})
    for strategy in ("low_level", "mid_level"):
        prep = chemo_ml.FusionPreprocessor(strategy=strategy)
        fitted = prep.fit_transform(train)
        transformed = prep.transform(test)
        expected, _, _ = chemo_ml.prepare_fused_features(train, strategy=strategy)
        np.testing.assert_allclose(fitted, expected)
        assert np.linalg.norm(transformed) > 10


def test_block_scaling_applies_after_standardization():
    df = pd.DataFrame({"VK_1": [1., 2., 4.], "VK_2": [4., 2., 1.], "FI": [1., 3., 2.]})
    scaled, _, _ = chemo_ml.prepare_fused_features(df, block_scaling=True)
    assert np.isclose(np.var(scaled[:, :2], axis=0).sum(), 1.0)
    assert np.isclose(np.var(scaled[:, 2]), 1.0)


def test_mid_level_retains_other_analytical_blocks():
    df = pd.DataFrame({"VK_1": [1., 2., 3., 4.], "VK_2": [2., 4., 1., 3.], "VK_3": [4., 2., 3., 1.], "FTIR_peak": [1., 3., 4., 2.]})
    features, names, blocks = chemo_ml.prepare_fused_features(df, strategy="mid_level")
    assert "FTIR_peak" in names
    assert blocks["FTIR_peak"] == "FTIR"
    assert features.shape[1] == len(names)


def test_train_plsda_model_metrics():
    """Тест обучения модели PLS-DA и расчета диагностических метрик."""
    df, y = chemo_ml.generate_multimodal_benchmark()
    X = df.drop(columns=["Sample_ID"])

    res = chemo_ml.train_plsda_model(X, y.values, n_components=2, fusion_strategy="low_level")

    # Проверка ключевых метрик
    assert "R2X" in res and res["R2X"] > 0
    assert "R2Y" in res and res["R2Y"] > 0
    assert "Q2" in res and res["Q2"] > 50.0  # Для четко разделенного бенчмарка Q2 высокий
    assert "Accuracy" in res and res["Accuracy"] >= 90.0
    assert "Confusion_Matrix" in res
    expected_cv = (res["y_cv_pred"].reshape(-1) >= 0.5).astype(int)
    np.testing.assert_array_equal(res["CV_Class_Predictions"], expected_cv)
    assert res["CV_Accuracy"] == pytest.approx(np.mean(expected_cv == y.values) * 100)
    assert res["Confusion_Matrix"].shape == (2, 2)
    assert "Block_Contributions" in res

    # Проверка вклада блоков
    blocks = res["Block_Contributions"]
    assert "FT-ICR MS" in blocks
    assert "EEM-PARAFAC" in blocks
    assert "UV-Vis" in blocks
    assert np.isclose(sum(blocks.values()), 100.0, atol=1.0)

    # Проверка VIP
    vip_df = res["VIP_df"]
    assert not vip_df.empty
    assert "Descriptor" in vip_df.columns
    assert "VIP" in vip_df.columns
    assert "Block" in vip_df.columns


@pytest.mark.parametrize("trainer", [chemo_ml.train_plsda_model, chemo_ml.train_oplsda_model, chemo_ml.train_splsda_model])
def test_grouped_cv_keeps_replicates_together(trainer):
    rng = np.random.default_rng(13)
    groups = np.repeat(np.arange(8), 2)
    labels = np.repeat([0, 1, 0, 1, 0, 1, 0, 1], 2)
    frame = pd.DataFrame(rng.normal(size=(16, 4)), columns=["VK_1", "VK_2", "FI", "HIX"])
    result = trainer(frame, labels, groups=groups)
    assert result["CV_Scheme"] == "group-5-fold"
    for test in result["CV_Test_Indices"]:
        train = np.setdiff1d(np.arange(len(groups)), test)
        assert not set(groups[train]) & set(groups[test])
    assert sum(map(len, result["CV_Test_Indices"])) == len(groups)


def test_grouped_cv_rejects_missing_class_in_training_fold():
    X = pd.DataFrame({"VK_1": [1., 2., 3., 4.], "FI": [2., 3., 4., 5.]})
    with pytest.raises(ValueError, match="all classes"):
        chemo_ml.train_plsda_model(X, [0, 0, 1, 1], groups=["a", "a", "b", "b"])


def test_hotelling_ellipse():
    """Тест вычисления эллипса Хотеллинга T^2."""
    x = np.random.normal(0, 1, 30)
    y = np.random.normal(0, 1, 30)

    ell_x, ell_y = chemo_ml.compute_hotelling_ellipse(x, y, n_points=50, confidence=0.95)
    assert len(ell_x) == 50
    assert len(ell_y) == 50
    # Центр эллипса должен быть близок к среднему значению координат
    assert np.isclose(np.mean(ell_x), np.mean(x), atol=0.2)
    assert np.isclose(np.mean(ell_y), np.mean(y), atol=0.2)


def test_permutation_test():
    """Тест пермутационного теста валидации Q2."""
    df, y = chemo_ml.generate_multimodal_benchmark()
    X = df.drop(columns=["Sample_ID"])

    perm_res = chemo_ml.run_permutation_test(X, y.values, n_components=2, n_permutations=15, random_state=42)

    assert "q2_orig" in perm_res
    assert "perm_q2" in perm_res
    assert "p_val_q2" in perm_res
    assert len(perm_res["perm_q2"]) == 15
    assert 0.0 <= perm_res["p_val_q2"] <= 1.0


def test_hotelling_ellipsoid_3d():
    """Тест вычисления координат 3D эллипсоида Хотеллинга T^2."""
    x = np.random.normal(0, 1, 25)
    y = np.random.normal(0, 1, 25)
    z = np.random.normal(0, 1, 25)

    x_ell, y_ell, z_ell = chemo_ml.compute_hotelling_ellipsoid_3d(x, y, z, n_theta=20, n_phi=20)
    assert x_ell.shape == (20, 20)
    assert y_ell.shape == (20, 20)
    assert z_ell.shape == (20, 20)
    assert np.isclose(np.mean(x_ell), np.mean(x), atol=0.2)
    assert np.isclose(np.mean(y_ell), np.mean(y), atol=0.2)
    assert np.isclose(np.mean(z_ell), np.mean(z), atol=0.2)


def test_multiclass_plsda():
    """Тест мультиклассовой PLS-DA классификации (3 класса, 3D Scores, confusion matrix)."""
    df, _ = chemo_ml.generate_multimodal_benchmark()
    X = df.drop(columns=["Sample_ID"])
    # 3 класса
    y_multi = np.array(["Baikal", "Baikal", "Baikal", "Baikal", "Baikal",
                        "Lignin", "Lignin", "Lignin", "Lignin", "Lignin",
                        "Sediment", "Sediment", "Sediment", "Sediment"])

    res = chemo_ml.train_plsda_model(X, y_multi, n_components=3, fusion_strategy="low_level")
    assert res["is_multiclass"] is True
    assert len(res["classes"]) == 3
    assert res["Confusion_Matrix"].shape == (3, 3)
    assert "scores_t3" in res and len(res["scores_t3"]) == len(y_multi)
    assert res["ell_x_3d"].shape == (30, 30)

    # Проверка мультиклассового пермутационного теста
    perm_res = chemo_ml.run_permutation_test(X, y_multi, n_components=3, n_permutations=10, random_state=42)
    assert "q2_orig" in perm_res
    assert len(perm_res["perm_q2"]) == 10
    assert 0.0 <= perm_res["p_val_q2"] <= 1.0


def test_oplsda_model_and_splot():
    """Тест OPLS-DA модели: ортогональное расщепление вариаций и S-Plot."""
    df, y = chemo_ml.generate_multimodal_benchmark()
    X = df.drop(columns=["Sample_ID"])

    res = chemo_ml.train_oplsda_model(X, y.values, n_ortho=1, fusion_strategy="low_level")
    assert res["model_type"] == "OPLS-DA"
    assert "t_pred" in res and "t_ortho" in res
    assert len(res["t_pred"]) == len(df)
    assert res["R2X_pred"] > 0
    assert res["R2X_ortho"] > 0
    assert res["R2Y"] > 0

    s_plot = res["S_Plot_df"]
    assert isinstance(s_plot, pd.DataFrame)
    assert not s_plot.empty
    assert "p1_cov" in s_plot.columns
    assert "p_corr" in s_plot.columns
    assert "VIP" in s_plot.columns
    assert "Block" in s_plot.columns
    # p_corr должен лежать в интервале [-1, 1]
    assert (s_plot["p_corr"] >= -1.01).all() and (s_plot["p_corr"] <= 1.01).all()


def test_splsda_model():
    """Тест Sparse PLS-DA модели: L1-отбор признаков, разреженность весов и точность."""
    df, y = chemo_ml.generate_multimodal_benchmark()
    X = df.drop(columns=["Sample_ID"])

    res = chemo_ml.train_splsda_model(X, y.values, n_components=2, keep_x=10, fusion_strategy="low_level")
    assert res["model_type"] == "Sparse PLS-DA (sPLS-DA)"
    assert "Selected_Features" in res
    assert len(res["Selected_Features"]) > 0
    assert len(res["Selected_Features"]) <= 20  # До 10 признаков на компоненту
    assert res["Accuracy"] > 80.0
    assert "Sparse_Loadings_df" in res
    s_df = res["Sparse_Loadings_df"]
    assert "Is_Selected" in s_df.columns
    # Часть признаков должна быть строго обнулена благодаря разреженности
    assert (s_df["Absolute_Weight"] == 0.0).any()

def test_validate_n_components_bounds():
    """Тест валидации и ограничения числа латентных компонент (LVs) сверху и снизу."""
    assert chemo_ml.MAX_PLS_COMPONENTS == 5
    assert chemo_ml.MIN_PLS_COMPONENTS == 2

    # 1. Ограничение сверху (запрос больше максимума 5)
    clamped_high = chemo_ml.validate_n_components(n_components=12, n_samples=30, n_features=40)
    assert clamped_high == 5

    # 2. Ограничение сверху по числу образцов (n_samples - 1)
    clamped_samples = chemo_ml.validate_n_components(n_components=5, n_samples=4, n_features=40)
    assert clamped_samples == 3

    # 3. Ограничение сверху по числу признаков (n_features)
    clamped_features = chemo_ml.validate_n_components(n_components=5, n_samples=30, n_features=2)
    assert clamped_features == 2

    # 4. Кастомная верхняя граница max_components
    clamped_custom = chemo_ml.validate_n_components(n_components=10, n_samples=30, n_features=40, max_components=4)
    assert clamped_custom == 4

    # 5. Ограничение снизу при некорректном или нулевом значении
    clamped_low = chemo_ml.validate_n_components(n_components=0, n_samples=30, n_features=40)
    assert clamped_low == 2

    # 6. Проверка работы train_plsda_model с завышенным n_components
    df, y = chemo_ml.generate_multimodal_benchmark()
    X = df.drop(columns=["Sample_ID"])
    res = chemo_ml.train_plsda_model(X, y.values, n_components=25)
    assert "scores_t1" in res and "VIP_df" in res
    assert not res["VIP_df"].empty

