"""
Modul pemuatan data (Data Loader) dan pemeriksaan kualitas awal untuk Dry Bean Dataset.
Mendukung pembacaan cepat dari format .arff (utama) maupun .xlsx (cadangan).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .config import (
    ARFF_PATH,
    XLSX_PATH,
    COLUMN_RENAME_MAP,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def _load_from_arff(arff_path: Path) -> pd.DataFrame:
    """Membaca berkas Dry_Bean_Dataset.arff secara langsung ke DataFrame pandas."""
    attributes: list[str] = []
    data_start_idx: int = 0

    with arff_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        upper = line.upper()
        if upper.startswith("@ATTRIBUTE"):
            parts = line.split()
            attributes.append(parts[1])
        elif upper.startswith("@DATA"):
            data_start_idx = idx + 1
            break

    df = pd.read_csv(
        arff_path,
        skiprows=data_start_idx,
        header=None,
        names=attributes,
        na_values=["?"],
    )
    return df


def load_dry_bean_dataset(prefer_arff: bool = True) -> pd.DataFrame:
    """
    Memuat Dry Bean Dataset dan menormalisasi penamaan kolom.

    Parameters
    ----------
    prefer_arff : bool, default=True
        Jika True dan berkas .arff tersedia, membaca dari .arff (lebih cepat).
        Jika tidak, membaca dari berkas .xlsx.

    Returns
    -------
    pd.DataFrame
        DataFrame lengkap dengan 16 fitur morfologi numerik dan 1 kolom 'Class'.
    """
    if prefer_arff and ARFF_PATH.exists():
        df = _load_from_arff(ARFF_PATH)
    elif XLSX_PATH.exists():
        df = pd.read_excel(XLSX_PATH)
    else:
        raise FileNotFoundError(
            f"Berkas dataset tidak ditemukan di {ARFF_PATH} maupun {XLSX_PATH}."
        )

    df = df.rename(columns=COLUMN_RENAME_MAP)

    # Pastikan seluruh fitur morfologi bertipe float64 dan Class bertipe string bersih
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(np.float64)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.upper()

    return df[FEATURE_COLUMNS + [TARGET_COLUMN]]


def split_features_and_reference(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Memisahkan matriks fitur morfologi (X) dari kolom varietas referensi (y_ref).

    Penting (Prinsip Unsupervised Learning):
    Kolom 'Class' TIDAK BOLEH diikutsertakan dalam pra-pemrosesan, pelatihan,
    maupun penyetelan hiperparameter klastering.
    """
    X = df[FEATURE_COLUMNS].copy()
    y_ref = df[TARGET_COLUMN].copy()
    return X, y_ref


def inspect_data_quality(df: pd.DataFrame) -> dict[str, object]:
    """
    Menghasilkan ringkasan kualitas data, statistik deskriptif, deteksi pencilan (IQR),
    dan pasangan fitur dengan multikolinearitas tinggi (|r| >= 0.95).
    """
    X = df[FEATURE_COLUMNS]

    missing_per_col = df.isna().sum()
    duplicate_all_cols = int(df.duplicated().sum())
    duplicate_feature_rows = int(X.duplicated().sum())

    # Deteksi pencilan (outlier) dengan aturan 1.5 * IQR
    q1 = X.quantile(0.25)
    q3 = X.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outlier_mask = (X.lt(lower_bound)) | (X.gt(upper_bound))
    outlier_counts = outlier_mask.sum()

    desc = X.describe().T
    desc["median"] = X.median()
    desc["iqr"] = iqr
    desc["skewness"] = X.skew()
    desc["kurtosis"] = X.kurtosis()
    desc["outlier_count_iqr"] = outlier_counts
    desc["outlier_pct_iqr"] = (outlier_counts / len(X) * 100.0).round(2)

    # Pasangan fitur dengan korelasi sangat tinggi (|r| >= 0.95)
    corr_matrix = X.corr(method="pearson")
    high_corr_pairs: list[dict[str, object]] = []
    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r_val = float(corr_matrix.iloc[i, j])
            if abs(r_val) >= 0.95:
                high_corr_pairs.append(
                    {
                        "feature_1": cols[i],
                        "feature_2": cols[j],
                        "pearson_r": round(r_val, 5),
                    }
                )
    high_corr_df = pd.DataFrame(high_corr_pairs).sort_values(
        by="pearson_r", key=lambda s: s.abs(), ascending=False
    )

    return {
        "n_rows": int(len(df)),
        "n_features": len(FEATURE_COLUMNS),
        "missing_total": int(missing_per_col.sum()),
        "missing_per_col": missing_per_col,
        "duplicate_all_cols": duplicate_all_cols,
        "duplicate_feature_rows": duplicate_feature_rows,
        "descriptive_stats": desc,
        "correlation_matrix": corr_matrix,
        "high_correlation_pairs": high_corr_df,
        "reference_class_counts": df[TARGET_COLUMN].value_counts(),
    }
