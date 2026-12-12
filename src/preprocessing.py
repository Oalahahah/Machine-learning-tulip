"""
Modul pra-pemrosesan data (Data Preprocessing) dan pembagian data bebas kebocoran
(Anti-Data Leakage) untuk tugas Agglomerative Hierarchical Clustering.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage as scipy_linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler

from .config import FEATURE_COLUMNS, RANDOM_STATE

# Subset 10 fitur non-redundan (menghapus 6 fitur yang merupakan fungsi aljabar langsung
# atau berkorelasi sangat tinggi agar dimensi ukuran/kelonjongan tidak terhitung ganda):
# - ConvexArea (r=0.9999 dgn Area), EquivDiameter (r=0.9918 dgn Area), Perimeter (r=0.9667 dgn Area)
#   -> dihapus, diwakili oleh Area, MajorAxisLength, dan MinorAxisLength.
# - ShapeFactor3 (= Compactness^2, r=0.9987), Compactness (r=-0.987 dgn AspectRatio),
#   dan Eccentricity (fungsi aljabar monotonik sqrt(1 - 1/AspectRatio^2))
#   -> dihapus, diwakili oleh AspectRatio.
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
    raise ValueError(
        f"Scaler '{scaler_name}' tidak dikenali. Pilih 'standard' atau 'robust'."
    )


def prepare_train_validation_split(
    X: pd.DataFrame,
    y_ref: pd.Series,
    test_size: float = 0.20,
    scaler_name: str = "robust",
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


def evaluate_preprocessing_schemes(
    X_clean: pd.DataFrame,
    y_ref_clean: pd.Series,
    probe_k_values: tuple[int, ...] = (3, 4, 5, 6, 7, 8),
    probe_sample_size: int = 3500,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, PreprocessedSplit], str]:
    """
    Membandingkan StandardScaler vs RobustScaler (pada 16 fitur lengkap & 10 fitur
    non-redundan) secara murni unsupervised menggunakan rata-rata metrik internal
    lintas rentang k = 3..8 (tanpa mengasumsikan k = 7 dari label Class).

    Mengembalikan:
    - DataFrame perbandingan 4 skema
    - Cache objek PreprocessedSplit
    - Kunci skema 16-fitur terbaik yang dipilih secara konsisten berdasarkan skor komposit
      (agar seluruh 16 fitur morfologi pada ruang lingkup penelitian tetap dievaluasi dengan
      scaler yang terbukti paling tahan terhadap pencilan/skewness).
    """
    rng = np.random.default_rng(random_state)
    splits_cache: dict[str, PreprocessedSplit] = {}
    rows: list[dict[str, object]] = []

    for scaler_opt in ("robust", "standard"):
        for non_red in (False, True):
            key = f"{scaler_opt}_{'10fitur_nonredundan' if non_red else '16fitur_lengkap'}"
            sp = prepare_train_validation_split(
                X_clean,
                y_ref_clean,
                test_size=0.20,
                scaler_name=scaler_opt,
                use_non_redundant_features=non_red,
                random_state=random_state,
            )
            splits_cache[key] = sp

            n_train = sp.X_train_scaled.shape[0]
            if probe_sample_size < n_train:
                sub_idx = np.sort(
                    rng.choice(n_train, size=probe_sample_size, replace=False)
                )
                X_probe = sp.X_train_scaled[sub_idx]
            else:
                X_probe = sp.X_train_scaled

            Z_probe = scipy_linkage(pdist(X_probe, metric="euclidean"), method="ward")

            sils, dbis, chis = [], [], []
            for k in probe_k_values:
                lbl = fcluster(Z_probe, t=k, criterion="maxclust") - 1
                sils.append(float(silhouette_score(X_probe, lbl)))
                dbis.append(float(davies_bouldin_score(X_probe, lbl)))
                chis.append(float(calinski_harabasz_score(X_probe, lbl)))

            rows.append(
                {
                    "scheme_key": key,
                    "scaler": scaler_opt,
                    "feature_set": (
                        "10 Fitur Non-Redundan" if non_red else "16 Fitur Lengkap"
                    ),
                    "n_features": len(sp.feature_names),
                    "mean_silhouette_k3_to_k8": round(float(np.mean(sils)), 5),
                    "mean_davies_bouldin_k3_to_k8": round(float(np.mean(dbis)), 5),
                    "mean_calinski_harabasz_k3_to_k8": round(float(np.mean(chis)), 2),
                }
            )

    comp_df = pd.DataFrame(rows)
    # Pilih scaler terbaik pada 16 fitur lengkap secara konsisten berdasarkan metrik internal
    full16_df = comp_df[comp_df["n_features"] == len(FEATURE_COLUMNS)].copy()
    full16_df["r_sil"] = full16_df["mean_silhouette_k3_to_k8"].rank(ascending=False)
    full16_df["r_dbi"] = full16_df["mean_davies_bouldin_k3_to_k8"].rank(ascending=True)
    full16_df["score_rank"] = 0.6 * full16_df["r_sil"] + 0.4 * full16_df["r_dbi"]
    best_16_key = str(
        full16_df.sort_values(
            by=["score_rank", "mean_silhouette_k3_to_k8"], ascending=[True, False]
        ).iloc[0]["scheme_key"]
    )

    return comp_df, splits_cache, best_16_key
