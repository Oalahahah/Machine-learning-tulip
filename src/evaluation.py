"""
Modul evaluasi mendalam, interpretasi profil morfologi klaster, perhitungan daya
pembeda fitur (ANOVA F-score & Eta-Squared), dan analisis validasi eksternal post-hoc.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    v_measure_score,
)


def describe_cluster_morphology(z_row: pd.Series) -> str:
    """
    Memberikan label deskriptif morfologi otomatis berdasarkan nilai Z-score klaster
    pada fitur ukuran (Area) dan bentuk (AspectRatio, Roundness, Solidity).
    """
    area_z = float(z_row.get("Area", 0.0))
    ar_z = float(z_row.get("AspectRatio", 0.0))
    round_z = float(z_row.get("Roundness", 0.0))
    sol_z = float(z_row.get("Solidity", 0.0))

    if area_z > 2.0:
        size_desc = "Biji Raksasa (Giant)"
    elif area_z > 0.65:
        size_desc = "Biji Besar"
    elif area_z < -0.55:
        size_desc = "Biji Kecil"
    else:
        size_desc = "Biji Sedang"

    if ar_z > 0.9:
        shape_desc = "Sangat Lonjong/Silindris"
    elif round_z > 0.75:
        shape_desc = "Bulat Kompak"
    elif ar_z > 0.25:
        shape_desc = "Oval Memanjang"
    elif round_z < -0.6:
        shape_desc = "Tepi Tidak Beraturan"
    else:
        shape_desc = "Oval Seimbang"

    if sol_z < -1.0:
        shape_desc += " (Cekung/Solidity Rendah)"

    return f"{size_desc} - {shape_desc}"


def build_cluster_profiles(
    X_raw: pd.DataFrame,
    X_scaled: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Menyusun tabel profil tiap klaster dalam satuan asli (rata-rata fitur piksel/rasio)
    serta dalam satuan Z-score terstandarisasi untuk visualisasi perbandingan bentuk.
    """
    df_raw = X_raw[feature_names].copy()
    df_raw["Cluster"] = labels

    df_z = pd.DataFrame(X_scaled, columns=feature_names, index=X_raw.index)
    df_z["Cluster"] = labels

    counts = df_raw["Cluster"].value_counts().sort_index()
    pcts = (counts / len(df_raw) * 100.0).round(2)

    raw_means = df_raw.groupby("Cluster")[feature_names].mean()
    z_means = df_z.groupby("Cluster")[feature_names].mean()

    summary = pd.DataFrame(
        {
            "Cluster": counts.index,
            "Count": counts.values,
            "Percentage (%)": pcts.values,
            "Morphology_Profile": [
                describe_cluster_morphology(z_means.loc[c]) for c in counts.index
            ],
        }
    ).set_index("Cluster")

    profile_raw_df = summary.join(raw_means.round(4)).reset_index()
    profile_z_df = summary[["Count", "Percentage (%)", "Morphology_Profile"]].join(
        z_means.round(4)
    )
    return profile_raw_df, profile_z_df


def compute_feature_importance_anova(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """
    Menghitung daya pembeda masing-masing fitur morfologi antar klaster yang terbentuk
    menggunakan statistik ANOVA F-value dan Eta-Squared (proporsi varians fitur yang
    dijelaskan oleh pembagian klaster: SS_between / SS_total).
    """
    f_vals, p_vals = f_classif(X_scaled, labels)

    eta_sq_list: list[float] = []
    unique_clusters = np.unique(labels)
    grand_means = X_scaled.mean(axis=0)
    ss_total = np.sum((X_scaled - grand_means) ** 2, axis=0)

    ss_between = np.zeros(X_scaled.shape[1], dtype=np.float64)
    for c in unique_clusters:
        mask = labels == c
        n_c = int(np.sum(mask))
        c_mean = X_scaled[mask].mean(axis=0)
        ss_between += n_c * (c_mean - grand_means) ** 2

    eta_sq = np.divide(
        ss_between, ss_total, out=np.zeros_like(ss_between), where=ss_total > 0
    )
    for val in eta_sq:
        eta_sq_list.append(round(float(val), 5))

    imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "anova_f_score": np.round(f_vals, 2),
            "eta_squared": eta_sq_list,
            "p_value": p_vals,
        }
    ).sort_values(by="eta_squared", ascending=False)

    return imp_df.reset_index(drop=True)


def evaluate_external_posthoc(
    y_ref: pd.Series, labels: np.ndarray
) -> dict[str, object]:
    """
    Evaluasi eksternal POST-HOC: menyilangkan hasil klasterisasi tanpa label terhadap
    7 varietas biologis asli ('Class') semata-mata untuk analisis interpretasi & kesalahan.

    Metrik:
    - Adjusted Rand Index (ARI)
    - Normalized Mutual Information (NMI)
    - Homogeneity, Completeness, V-Measure
    - Cluster Purity (kemurnian mayoritas varietas per klaster)
    - Matriks Kontingensi (jumlah & persentase per varietas)
    """
    y_true = y_ref.to_numpy()
    ari = float(adjusted_rand_score(y_true, labels))
    nmi = float(normalized_mutual_info_score(y_true, labels))
    hom = float(homogeneity_score(y_true, labels))
    comp = float(completeness_score(y_true, labels))
    v_meas = float(v_measure_score(y_true, labels))

    contingency_counts = pd.crosstab(
        pd.Series(y_true, name="True_Variety"),
        pd.Series(labels, name="Cluster"),
    )
    # Kemurnian klaster: jumlah kelas mayoritas di tiap klaster dibagi total sampel
    purity = float(contingency_counts.max(axis=0).sum() / len(y_true))

    # Persentase distribusi tiap varietas jatuh ke klaster mana (baris berjumlah 100%)
    contingency_row_pct = (
        contingency_counts.div(contingency_counts.sum(axis=1), axis=0) * 100.0
    ).round(2)

    # Ringkasan varietas dominan per klaster
    cluster_majority: list[dict[str, object]] = []
    for col in contingency_counts.columns:
        col_series = contingency_counts[col]
        total_c = int(col_series.sum())
        top_var = str(col_series.idxmax())
        top_cnt = int(col_series.max())
        second_series = col_series.drop(index=top_var)
        second_var = str(second_series.idxmax()) if len(second_series) > 0 else "-"
        second_cnt = int(second_series.max()) if len(second_series) > 0 else 0
        cluster_majority.append(
            {
                "Cluster": int(col),
                "Cluster_Size": total_c,
                "Dominant_Variety": top_var,
                "Dominant_Share (%)": round(top_cnt / total_c * 100.0, 2),
                "Second_Variety": second_var,
                "Second_Share (%)": round(second_cnt / total_c * 100.0, 2),
            }
        )

    return {
        "adjusted_rand_index": round(ari, 5),
        "normalized_mutual_info": round(nmi, 5),
        "homogeneity": round(hom, 5),
        "completeness": round(comp, 5),
        "v_measure": round(v_meas, 5),
        "cluster_purity": round(purity, 5),
        "contingency_counts": contingency_counts,
        "contingency_row_pct": contingency_row_pct,
        "cluster_majority_df": pd.DataFrame(cluster_majority),
    }
