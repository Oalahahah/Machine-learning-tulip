"""
Modul pemodelan utama (Agglomerative Hierarchical Clustering), analisis hierarki
SciPy (Dendrogram & Cophenetic Correlation), penyetelan hiperparameter (Grid Search),
pemodelan baseline pembanding (K-Means), dan uji stabilitas klaster pada data validasi.
"""

from __future__ import annotations

import tempfile
import time
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage as scipy_linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    pairwise_distances_argmin,
    silhouette_score,
)

from .config import (
    DISTANCE_METRICS_BY_LINKAGE,
    K_RANGE,
    LINKAGE_METHODS,
    RANDOM_STATE,
)


def compute_cluster_internal_metrics(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    precomputed_euc_dist: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Menghitung metrik evaluasi internal klastering beserta distribusi ukuran klaster."""
    unique_labels, counts = np.unique(labels, return_counts=True)
    n_total = len(labels)

    if len(unique_labels) < 2 or len(unique_labels) >= n_total:
        return {
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
            "min_cluster_size": int(counts.min()),
            "max_cluster_size": int(counts.max()),
            "max_cluster_pct": round(float(counts.max() / n_total * 100.0), 2),
        }

    if precomputed_euc_dist is not None:
        sil = float(
            silhouette_score(precomputed_euc_dist, labels, metric="precomputed")
        )
    else:
        sil = float(silhouette_score(X_scaled, labels))
    dbi = float(davies_bouldin_score(X_scaled, labels))
    chi = float(calinski_harabasz_score(X_scaled, labels))

    return {
        "silhouette": round(sil, 5),
        "davies_bouldin": round(dbi, 5),
        "calinski_harabasz": round(chi, 2),
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "max_cluster_pct": round(float(counts.max() / n_total * 100.0), 2),
    }


def compute_scipy_hierarchies_and_cpcc(
    X_scaled: np.ndarray,
    linkage_methods: list[str] | None = None,
    metric: str = "euclidean",
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """
    Menghitung matriks hierarki (linkage matrix Z) untuk setiap metode linkage
    dan menghitung Cophenetic Correlation Coefficient (CPCC).

    CPCC mengukur korelasi antara jarak asli antar titik dengan tinggi penggabungan
    di dendrogram (semakin mendekati 1.0, semakin setia struktur pohon menjaga jarak asli).
    """
    methods = linkage_methods or LINKAGE_METHODS
    condensed_dist = pdist(X_scaled, metric=metric)

    linkage_matrices: dict[str, np.ndarray] = {}
    cpcc_rows: list[dict[str, object]] = []

    for method in methods:
        t0 = time.perf_counter()
        Z = scipy_linkage(condensed_dist, method=method)
        cpcc_val, _ = cophenet(Z, condensed_dist)
        elapsed = time.perf_counter() - t0

        linkage_matrices[method] = Z
        cpcc_rows.append(
            {
                "linkage": method,
                "distance_metric": metric,
                "cophenetic_correlation": round(float(cpcc_val), 5),
                "max_merge_distance": round(float(Z[-1, 2]), 4),
                "fit_time_sec": round(elapsed, 3),
            }
        )

    cpcc_df = pd.DataFrame(cpcc_rows).sort_values(
        by="cophenetic_correlation", ascending=False
    )
    return linkage_matrices, cpcc_df


def run_ahc_hyperparameter_search(
    X_train_scaled: np.ndarray,
    k_range: list[int] | None = None,
    distance_metrics_by_linkage: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """
    Menjalankan Grid Search sistematis pada AgglomerativeClustering untuk seluruh
    kombinasi valid dari (linkage, metric, n_clusters).

    Menggunakan parameter resmi `memory` pada AgglomerativeClustering agar pohon hierarki
    untuk setiap pasangan (linkage, metric) cukup dibangun satu kali lalu dipotong cepat
    untuk k = 2..10, serta matriks jarak Euclidean terprakomputasi untuk Silhouette Score.
    """
    ks = k_range or K_RANGE
    grid_spec = distance_metrics_by_linkage or DISTANCE_METRICS_BY_LINKAGE

    euc_dist = pairwise_distances(X_train_scaled, metric="euclidean")
    np.fill_diagonal(euc_dist, 0.0)

    rows: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory() as tmp_cache_dir:
        for linkage_name, metric_list in grid_spec.items():
            for metric_name in metric_list:
                for k in ks:
                    t0 = time.perf_counter()
                    model = AgglomerativeClustering(
                        n_clusters=k,
                        linkage=linkage_name,
                        metric=metric_name,
                        memory=tmp_cache_dir,
                    )
                    labels = model.fit_predict(X_train_scaled)
                    elapsed = time.perf_counter() - t0

                    metrics = compute_cluster_internal_metrics(
                        X_train_scaled, labels, precomputed_euc_dist=euc_dist
                    )
                    # Flag deteksi chaining effect / klaster degeneratif:
                    # bila 1 klaster menampung > 85% data atau ada klaster berukuran < 15 sampel
                    is_degenerate = bool(
                        metrics["max_cluster_pct"] > 85.0
                        or metrics["min_cluster_size"] < 15
                    )

                    rows.append(
                        {
                            "model_family": "AgglomerativeClustering",
                            "linkage": linkage_name,
                            "metric": metric_name,
                            "n_clusters": k,
                            **metrics,
                            "is_degenerate_chaining": is_degenerate,
                            "fit_time_sec": round(elapsed, 3),
                        }
                    )

    return pd.DataFrame(rows)


def select_best_ahc_configuration(
    tuning_df: pd.DataFrame, min_clusters_domain: int = 4
) -> dict[str, object]:
    """
    Memilih konfigurasi Agglomerative Clustering terbaik berdasarkan metrik internal
    tanpa menyentuh label Class sama sekali:
    1. Menyaring konfigurasi non-degeneratif (bebas chaining ekstrem di mana 1 klaster > 85% data).
    2. Menyediakan dua rekomendasi transparan:
       - 'global_non_degenerate': Silhouette tertinggi pada seluruh k >= 2 yang seimbang.
       - 'granular_varietal' (k >= min_clusters_domain): konfigurasi terbaik untuk pemisahan
         sub-kelompok morfologi varietas kacang (mempertimbangkan Silhouette tinggi & Davies-Bouldin rendah).
    """
    valid_df = tuning_df[~tuning_df["is_degenerate_chaining"]].copy()
    if valid_df.empty:
        valid_df = tuning_df.copy()

    global_best = valid_df.sort_values(
        by=["silhouette", "davies_bouldin"], ascending=[False, True]
    ).iloc[0]

    granular_pool = valid_df[valid_df["n_clusters"] >= min_clusters_domain].copy()
    if granular_pool.empty:
        granular_pool = valid_df.copy()

    # Skor komposit peringkat (rank-based) antara Silhouette, DBI, dan Calinski-Harabasz
    granular_pool["rank_sil"] = granular_pool["silhouette"].rank(ascending=False)
    granular_pool["rank_dbi"] = granular_pool["davies_bouldin"].rank(ascending=True)
    granular_pool["rank_chi"] = granular_pool["calinski_harabasz"].rank(ascending=False)
    granular_pool["composite_rank"] = (
        0.50 * granular_pool["rank_sil"]
        + 0.30 * granular_pool["rank_dbi"]
        + 0.20 * granular_pool["rank_chi"]
    )

    granular_best = granular_pool.sort_values(
        by=["composite_rank", "silhouette"], ascending=[True, False]
    ).iloc[0]

    return {
        "global_best": global_best.to_dict(),
        "granular_best": granular_best.to_dict(),
    }


def run_kmeans_baseline(
    X_train_scaled: np.ndarray,
    k_range: list[int] | None = None,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Menjalankan metode baseline pembanding K-Means Clustering pada rentang k yang sama,
    mencatat Inertia (untuk kurva Elbow) dan seluruh metrik evaluasi internal.
    """
    ks = k_range or K_RANGE
    rows: list[dict[str, object]] = []

    for k in ks:
        t0 = time.perf_counter()
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_train_scaled)
        elapsed = time.perf_counter() - t0

        metrics = compute_cluster_internal_metrics(X_train_scaled, labels)
        rows.append(
            {
                "model_family": "KMeans_Baseline",
                "linkage": "kmeans_centroid",
                "metric": "euclidean",
                "n_clusters": k,
                "inertia": round(float(km.inertia_), 2),
                **metrics,
                "is_degenerate_chaining": False,
                "fit_time_sec": round(elapsed, 3),
            }
        )

    return pd.DataFrame(rows)


def evaluate_validation_stability(
    X_train_scaled: np.ndarray,
    train_labels: np.ndarray,
    X_val_scaled: np.ndarray,
    linkage_name: str,
    metric_name: str,
    n_clusters: int,
) -> dict[str, object]:
    """
    Menguji konsistensi dan stabilitas struktur klaster pada Data Validasi (20% held-out)
    yang tidak pernah dilihat saat penskalaan maupun tuning hiperparameter:
    1. Melatih AHC dengan hiperparameter terpilih secara independen pada X_val_scaled.
    2. Menghitung metrik internal pada X_val_scaled dan membandingkannya terhadap X_train_scaled
       (memeriksa apakah kualitas klaster konsisten atau mengalami degradasi).
    3. Memetakan tiap titik X_val_scaled ke centroid klaster terdekat dari X_train_scaled, lalu
       menghitung Adjusted Rand Index (ARI) terhadap klasterisasi AHC independen pada X_val_scaled.
    """
    val_model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_name,
        metric=metric_name,
    )
    val_labels_independent = val_model.fit_predict(X_val_scaled)

    train_metrics = compute_cluster_internal_metrics(X_train_scaled, train_labels)
    val_metrics = compute_cluster_internal_metrics(X_val_scaled, val_labels_independent)

    # Hitung centroid tiap klaster pada data latih untuk proyeksi terdekat
    unique_clusters = np.unique(train_labels)
    train_centroids = np.vstack(
        [X_train_scaled[train_labels == c].mean(axis=0) for c in unique_clusters]
    )
    projected_idx = pairwise_distances_argmin(
        X_val_scaled, train_centroids, metric=metric_name
    )
    val_labels_projected = unique_clusters[projected_idx]

    stability_ari = float(
        adjusted_rand_score(val_labels_projected, val_labels_independent)
    )

    return {
        "linkage": linkage_name,
        "metric": metric_name,
        "n_clusters": n_clusters,
        "train_silhouette": train_metrics["silhouette"],
        "val_silhouette": val_metrics["silhouette"],
        "silhouette_diff": round(
            abs(float(train_metrics["silhouette"]) - float(val_metrics["silhouette"])),
            5,
        ),
        "train_davies_bouldin": train_metrics["davies_bouldin"],
        "val_davies_bouldin": val_metrics["davies_bouldin"],
        "stability_ari_train_vs_val": round(stability_ari, 5),
        "val_labels_independent": val_labels_independent,
        "val_labels_projected": val_labels_projected,
    }
