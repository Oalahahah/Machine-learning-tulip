"""
Modul pra-pemrosesan data (Data Preprocessing) dan pembagian data bebas kebocoran
(Anti-Data Leakage) untuk tugas Agglomerative Hierarchical Clustering.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler

from .config import FEATURE_COLUMNS, RANDOM_STATE

# Subset fitur non-redundan (menghapus fitur yang merupakan fungsi aljabar langsung
# dengan |r| > 0.98 agar dimensi ukuran tidak mendapat bobot berlipat ganda pada jarak Euclidean):
# - ConvexArea (r=0.9999 dengan Area) & EquivDiameter (r=0.9918 dengan Area) & Perimeter (r=0.9667) -> diwakili Area & Major/MinorAxisLength
# - ShapeFactor3 (secara matematis = Compactness^2, r=0.9987) & Compactness (r=-0.987 dengan AspectRatio) -> diwakili AspectRatio & Eccentricity
NON_REDUNDANT_FEATURES: list[str] = [
    "Area",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRatio",
    "Extent",
    "Solidity",
    "Roundness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor4",
]


@dataclass
class PreprocessedSplit:
    """Wadah data hasil pembagian dan penskalaan bebas data leakage."""

    X_train_raw: pd.DataFrame
    X_val_raw: pd.DataFrame
    X_train_scaled: np.ndarray
    X_val_scaled: np.ndarray
    y_train_ref: pd.Series
    y_val_ref: pd.Series
    feature_names: list[str]
    scaler_name: str
    scaler: StandardScaler | RobustScaler


def deduplicate_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Menghapus baris duplikat berdasarkan 16 fitur morfologi.

    Alasan teknis pada Hierarchical Clustering:
    Dua observasi dengan vektor fitur identik memiliki jarak d(x_i, x_j) = 0,
    sehingga langsung bergabung pada tinggi dendrogram 0 dan menggeser bobot
    rata-rata klaster pada metode Average/Ward tanpa memberi informasi struktur baru.
    """
    before = len(df)
    df_clean = df.drop_duplicates(subset=FEATURE_COLUMNS, keep="first").reset_index(
        drop=True
    )
    removed = before - len(df_clean)
    return df_clean, removed


def build_scaler(scaler_name: str) -> StandardScaler | RobustScaler:
    """Membuat objek scaler berdasarkan nama ('standard' atau 'robust')."""
    key = scaler_name.strip().lower()
    if key == "standard":
        return StandardScaler()
    if key == "robust":
        return RobustScaler()
    raise ValueError(f"Scaler '{scaler_name}' tidak dikenali. Pilih 'standard' atau 'robust'.")


def prepare_train_validation_split(
    X: pd.DataFrame,
    y_ref: pd.Series,
    test_size: float = 0.20,
    scaler_name: str = "standard",
    use_non_redundant_features: bool = False,
    random_state: int = RANDOM_STATE,
) -> PreprocessedSplit:
    """
    Membagi data menjadi Data Latih (80%) dan Data Validasi/Uji (20%), lalu melakukan
    penskalaan fitur TANPA KEBOCORAN DATA (scaler.fit hanya pada X_train).

    Catatan Unsupervised:
    Pembagian dilakukan secara acak murni (tanpa stratifikasi pada y_ref) agar label
    referensi benar-benar tidak menyentuh alur persiapan data. y_ref hanya ikut terpotong
    sesuai indeks baris untuk keperluan analisis post-hoc di tahap akhir.
    """
    selected_cols = (
        NON_REDUNDANT_FEATURES if use_non_redundant_features else FEATURE_COLUMNS
    )
    X_sub = X[selected_cols].copy()

    X_train_raw, X_val_raw, y_train_ref, y_val_ref = train_test_split(
        X_sub,
        y_ref,
        test_size=test_size,
        shuffle=True,
        random_state=random_state,
    )

    scaler = build_scaler(scaler_name)
    # ANTI-DATA LEAKAGE: fit_transform HANYA pada data latih, transform saja pada data validasi
    X_train_scaled = scaler.fit_transform(X_train_raw.to_numpy(dtype=np.float64))
    X_val_scaled = scaler.transform(X_val_raw.to_numpy(dtype=np.float64))

    return PreprocessedSplit(
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_train_scaled=X_train_scaled,
        X_val_scaled=X_val_scaled,
        y_train_ref=y_train_ref,
        y_val_ref=y_val_ref,
        feature_names=list(selected_cols),
        scaler_name=scaler_name,
        scaler=scaler,
    )
