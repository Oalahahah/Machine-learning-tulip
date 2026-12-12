"""
Modul pemodelan utama (Agglomerative Hierarchical Clustering), analisis hierarki
SciPy (Dendrogram & Cophenetic Correlation), perhitungan WSS/Inertia & titik Elbow,
penyetelan hiperparameter (Grid Search cepat berbasis pemotongan pohon SciPy),
pemodelan baseline pembanding (K-Means), dan uji stabilitas klaster pada data validasi.
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage as scipy_linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances_argmin,
    silhouette_score,
)

from .config import (
    DISTANCE_METRICS_BY_LINKAGE,
    K_RANGE,
    LINKAGE_METHODS,
    RANDOM_STATE,
)

# Ambang deteksi degenerasi chaining berbasis Teori Informasi & Ekspektasi Seragam:
# 1. Normalized Shannon Cluster Entropy H_norm = -sum(p_c ln p_c) / ln(k) < 0.35
#    (distribusi ukuran klaster kehilangan >65% entropi keseimbangan seragam), ATAU
# 2. Rasio klaster terkecil terhadap ekspektasi ukuran seragam (N / k) < 0.01
#    (terbentuk klaster serpihan/pencilan berukuran <1% dari porsi rata-rata N/k).
MIN_NORMALIZED_ENTROPY: float = 0.35
MIN_EXPECTED_SIZE_RATIO: float = 0.01


def compute_wss_inertia(X_scaled: np.ndarray, labels: np.ndarray) -> float:
    """
    Menghitung Within-Cluster Sum of Squares (WSS / SSE / Inertia) di ruang fitur:
        WSS = sum_{c} sum_{x_i in C_c} ||x_i - mu_c||_2^2
    Digunakan untuk kurva Elbow baik pada Agglomerative Clustering maupun K-Means.
    """
    wss = 0.0
    for c in np.unique(labels):
        pts = X_scaled[labels == c]
        if len(pts) > 0:
            diff = pts - pts.mean(axis=0)
            wss += float(np.sum(diff * diff))
    return round(wss, 2)


def compute_cluster_balance_stats(
    labels: np.ndarray,
) -> dict[str, float | int | bool]:
    """
    Menghitung statistik keseimbangan ukuran klaster termasuk Normalized Shannon Entropy
    untuk mendeteksi efek perantaian (chaining effect) secara objektif tanpa angka arbitrer.
    """
    unique_labels, counts = np.unique(labels, return_counts=True)
    n_total = len(labels)
    k = len(unique_labels)

    probs = counts.astype(np.float64) / float(n_total)
    if k > 1:
        shannon_h = -float(np.sum(probs * np.log(np.clip(probs, 1e-15, 1.0))))
        norm_entropy = shannon_h / float(np.log(k))
    else:
        norm_entropy = 0.0

    expected_uniform_size = float(n_total) / float(max(k, 1))
    min_expected_ratio = float(counts.min()) / expected_uniform_size

    is_degenerate = bool(
        norm_entropy < MIN_NORMALIZED_ENTROPY
        or min_expected_ratio < MIN_EXPECTED_SIZE_RATIO
    )

    return {
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "max_cluster_pct": round(float(counts.max() / n_total * 100.0), 2),
        "normalized_entropy": round(norm_entropy, 5),
        "min_expected_size_ratio": round(min_expected_ratio, 5),
        "is_degenerate_chaining": is_degenerate,
    }


def compute_cluster_internal_metrics(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    silhouette_sample_size: int | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, float | int | bool]:
    """Menghitung metrik internal klastering lengkap (WSS, Silhouette, DBI, CH, & Entropi)."""
    balance = compute_cluster_balance_stats(labels)
    unique_labels = np.unique(labels)
    n_total = len(labels)

    wss = compute_wss_inertia(X_scaled, labels)

    if len(unique_labels) < 2 or len(unique_labels) >= n_total:
        return {
            "wss_inertia": wss,
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
            **balance,
        }

    sample_n = (
        min(silhouette_sample_size, n_total)
        if silhouette_sample_size is not None and silhouette_sample_size < n_total
        else None
    )
    if sample_n is not None:
        rng = np.random.default_rng(random_state)
        # Pastikan setiap klaster (termasuk klaster singleton berukuran 1 akibat efek chaining
        # pada Single Linkage) terwakili di dalam subsample agar jumlah label unik tetap = k.
        must_idx: list[int] = []
        pool_idx: list[int] = []
        for c in unique_labels:
            c_idx = np.where(labels == c)[0]
            if len(c_idx) <= 2:
                must_idx.extend(c_idx.tolist())
            else:
                picked = rng.choice(c_idx, size=2, replace=False)
                must_idx.extend(picked.tolist())
                rem = np.setdiff1d(c_idx, picked, assume_unique=True)
                pool_idx.extend(rem.tolist())

        n_needed = max(0, sample_n - len(must_idx))
        if n_needed > 0 and len(pool_idx) > 0:
            extra = rng.choice(
                np.asarray(pool_idx, dtype=np.int64),
                size=min(n_needed, len(pool_idx)),
                replace=False,
            )
            sub_idx = np.concatenate(
                [np.asarray(must_idx, dtype=np.int64), extra]
            )
        else:
            sub_idx = np.asarray(must_idx, dtype=np.int64)

        sil = float(silhouette_score(X_scaled[sub_idx], labels[sub_idx]))
    else:
        sil = float(silhouette_score(X_scaled, labels))
    dbi = float(davies_bouldin_score(X_scaled, labels))
    chi = float(calinski_harabasz_score(X_scaled, labels))

    return {
        "wss_inertia": wss,
        "silhouette": round(sil, 5),
        "davies_bouldin": round(dbi, 5),
        "calinski_harabasz": round(chi, 2),
        **balance,
    }


def detect_elbow_k(ks: list[int], wss_values: list[float]) -> int:
    """
    Mendeteksi titik siku (Elbow k*) secara matematis menggunakan metode Kneedle /
    Jarak Tegak Lurus Maksimum terhadap garis tali busur (chord) antara k_min dan k_max.
    """
    x = np.asarray(ks, dtype=np.float64)
    y = np.asarray(wss_values, dtype=np.float64)

    x_norm = (x - x.min()) / max(x.max() - x.min(), 1e-12)
    y_norm = (y - y.min()) / max(y.max() - y.min(), 1e-12)

    # Garis lurus dari (x_norm[0], y_norm[0]) ke (x_norm[-1], y_norm[-1])
    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = float(np.linalg.norm(line_vec))
    if line_len < 1e-12:
        return int(ks[len(ks) // 2])

    distances = []
    for xi, yi in zip(x_norm, y_norm):
        pt = np.array([xi, yi])
        # Jarak tegak lurus 2D dari titik kurva ke garis chord
        cross_2d = abs(
            line_vec[0] * (p1[1] - pt[1]) - (p1[0] - pt[0]) * line_vec[1]
        )
        distances.append(cross_2d / line_len)

    best_idx = int(np.argmax(distances))
    return int(ks[best_idx])


def compute_scipy_hierarchies_and_cpcc(
    X_scaled: np.ndarray,
    linkage_methods: list[str] | None = None,
    metric: str = "euclidean",
    cpcc_max_samples: int | None = 3500,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """
    Menghitung matriks hierarki penuh (Z) pada X_scaled untuk setiap metode linkage,
    serta memisahkan pencatatan waktu konstruksi pohon (`linkage_fit_time_sec`) dari
    waktu evaluasi Cophenetic Correlation (`cpcc_eval_time_sec`).

    Catatan Metodologis Penting:
    - Untuk Single, Complete, dan Average, tinggi penggabungan berada pada skala jarak
      berpasangan ultrametrik yang sebanding langsung dengan CPCC.
    - Untuk Ward, tinggi penggabungan merepresentasikan akar kenaikan varians tertimbang
      ukuran klaster (Delta-SSE = sqrt(2|A||B|/(|A|+|B|)) * ||mu_A - mu_B||_2), BUKAN
      jarak ultrametrik langsung. Oleh karena itu nilai CPCC Ward tidak boleh ditafsirkan
      sebagai buruknya partisi, melainkan perbedaan definisi fungsi objektif tinggi pohon.
    """
    methods = linkage_methods or LINKAGE_METHODS
    scipy_metric = "cityblock" if metric == "manhattan" else metric

    t_dist0 = time.perf_counter()
    condensed_full = pdist(X_scaled, metric=scipy_metric)
    pdist_time = time.perf_counter() - t_dist0

    # Untuk efisiensi evaluasi CPCC (yang berorde O(N^2) memori tambahan), bila cpcc_max_samples
    # diset < N, CPCC dihitung pada subsample deterministik (mis. 3.500 titik = >6,1 juta pasang
    # jarak dengan galat standar < 0.0005), sedangkan matriks Z utama TETAP dibangun pada X_scaled penuh.
    use_sub_cpcc = (
        cpcc_max_samples is not None and cpcc_max_samples < X_scaled.shape[0]
    )
    if use_sub_cpcc:
        rng = np.random.default_rng(random_state)
        sub_idx = np.sort(
            rng.choice(X_scaled.shape[0], size=cpcc_max_samples, replace=False)
        )
        X_cpcc = X_scaled[sub_idx]
        condensed_cpcc = pdist(X_cpcc, metric=scipy_metric)
    else:
        condensed_cpcc = condensed_full

    linkage_matrices: dict[str, np.ndarray] = {}
    cpcc_rows: list[dict[str, object]] = []

    for method in methods:
        t0 = time.perf_counter()
        Z_full = scipy_linkage(condensed_full, method=method)
        fit_elapsed = time.perf_counter() - t0

        t1 = time.perf_counter()
        if use_sub_cpcc:
            Z_cpcc = scipy_linkage(condensed_cpcc, method=method)
            cpcc_val, _ = cophenet(Z_cpcc, condensed_cpcc)
        else:
            cpcc_val, _ = cophenet(Z_full, condensed_full)
        cpcc_elapsed = time.perf_counter() - t1

        height_scale = (
            "Variance-Weighted Delta-SSE (Tidak Sebanding Langsung pada CPCC)"
            if method == "ward"
            else "Ultrametric Pairwise Distance (Sebanding Langsung pada CPCC)"
        )

        linkage_matrices[method] = Z_full
        cpcc_rows.append(
            {
                "linkage": method,
                "distance_metric": metric,
                "cophenetic_correlation": round(float(cpcc_val), 5),
                "height_scale_definition": height_scale,
                "max_merge_height": round(float(Z_full[-1, 2]), 4),
                "pdist_time_sec": round(pdist_time, 3),
                "linkage_fit_time_sec": round(fit_elapsed, 3),
                "cpcc_eval_time_sec": round(cpcc_elapsed, 3),
                "cpcc_evaluated_on_n": (
                    int(cpcc_max_samples) if use_sub_cpcc else int(X_scaled.shape[0])
                ),
            }
        )

    cpcc_df = pd.DataFrame(cpcc_rows).sort_values(
        by="cophenetic_correlation", ascending=False
    )
    return linkage_matrices, cpcc_df


def cut_linkage_tree(Z: np.ndarray, n_clusters: int) -> np.ndarray:
    """Memotong matriks hierarki Z menjadi tepat n_clusters label berbasis-0 (0..k-1)."""
    raw_labels = fcluster(Z, t=n_clusters, criterion="maxclust")
    # Re-index secara berurutan 0..k_actual-1
    _, inv = np.unique(raw_labels, return_inverse=True)
    return inv.astype(np.int64)


def run_ahc_hyperparameter_search(
    X_train_scaled: np.ndarray,
    k_range: list[int] | None = None,
    distance_metrics_by_linkage: dict[str, list[str]] | None = None,
    precomputed_euclidean_Z: dict[str, np.ndarray] | None = None,
    silhouette_sample_size: int | None = 5000,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    """
    Menjalankan Grid Search sistematis pada seluruh kombinasi valid (linkage, metric, k).

    Optimasi Kecepatan Eksak:
    Menggunakan konstruksi pohon hierarki tingkat-C (`scipy.cluster.hierarchy.linkage`)
    satu kali untuk setiap pasangan (linkage, metric) — menggunakan kembali `precomputed_euclidean_Z`
    bila tersedia — lalu memotong pohon secara instan untuk setiap k dalam k_range.
    Untuk metrik cosine yang mengandung pasangan vektor kolinear sangat rapat, bila pdist cosine
    memiliki nilai negatif mikroskopis akibat presisi floating-point, otomatis di-clip ke >= 0.
    """
    ks = k_range or K_RANGE
    grid_spec = distance_metrics_by_linkage or DISTANCE_METRICS_BY_LINKAGE

    all_trees: dict[tuple[str, str], np.ndarray] = {}
    condensed_by_metric: dict[str, np.ndarray] = {}
    pdist_times: dict[str, float] = {}

    rows: list[dict[str, object]] = []

    for linkage_name, metric_list in grid_spec.items():
        for metric_name in metric_list:
            tree_build_time = 0.0
            if (
                metric_name == "euclidean"
                and precomputed_euclidean_Z is not None
                and linkage_name in precomputed_euclidean_Z
            ):
                Z = precomputed_euclidean_Z[linkage_name]
            else:
                scipy_m = "cityblock" if metric_name == "manhattan" else metric_name
                if scipy_m not in condensed_by_metric:
                    t_d = time.perf_counter()
                    d_arr = pdist(X_train_scaled, metric=scipy_m)
                    d_arr = np.clip(d_arr, 0.0, None)
                    condensed_by_metric[scipy_m] = d_arr
                    pdist_times[scipy_m] = time.perf_counter() - t_d

                t0 = time.perf_counter()
                Z = scipy_linkage(condensed_by_metric[scipy_m], method=linkage_name)
                tree_build_time = time.perf_counter() - t0 + pdist_times[scipy_m]

            all_trees[(linkage_name, metric_name)] = Z

            for idx_k, k in enumerate(ks):
                t_cut0 = time.perf_counter()
                labels = cut_linkage_tree(Z, n_clusters=k)
                cut_time = time.perf_counter() - t_cut0

                metrics = compute_cluster_internal_metrics(
                    X_train_scaled,
                    labels,
                    silhouette_sample_size=silhouette_sample_size,
                    random_state=random_state,
                )

                rows.append(
                    {
                        "model_family": "AgglomerativeClustering",
                        "linkage": linkage_name,
                        "metric": metric_name,
                        "n_clusters": k,
                        **metrics,
                        "tree_fit_time_sec": (
                            round(tree_build_time, 3) if idx_k == 0 else 0.0
                        ),
                        "cut_time_sec": round(cut_time, 4),
                    }
                )

    return pd.DataFrame(rows), all_trees


def run_kmeans_baseline(
    X_train_scaled: np.ndarray,
    k_range: list[int] | None = None,
    silhouette_sample_size: int | None = 5000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Menjalankan metode baseline pembanding K-Means Clustering pada rentang k yang sama,
    mencatat WSS/Inertia (untuk kurva Elbow) dan seluruh metrik evaluasi internal.
    """
    ks = k_range or K_RANGE
    rows: list[dict[str, object]] = []

    for k in ks:
        t0 = time.perf_counter()
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_train_scaled)
        elapsed = time.perf_counter() - t0

        metrics = compute_cluster_internal_metrics(
            X_train_scaled,
            labels,
            silhouette_sample_size=silhouette_sample_size,
            random_state=random_state,
        )
        rows.append(
            {
                "model_family": "KMeans_Baseline",
                "linkage": "kmeans_centroid",
                "metric": "euclidean",
                "n_clusters": k,
                "inertia": round(float(km.inertia_), 2),
                **metrics,
                "fit_time_sec": round(elapsed, 3),
            }
        )

    return pd.DataFrame(rows)


def select_best_ahc_configuration(
    tuning_df: pd.DataFrame,
) -> dict[str, object]:
    """
    Memilih konfigurasi Agglomerative Clustering terbaik secara MURNI UNSUPERVISED
    (tanpa menggunakan informasi jumlah kelas varietas k=7 sama sekali):

    1. Menentukan titik siku (Elbow k_elbow) dari kurva WSS/Inertia Ward Linkage menggunakan
       metode geometris Kneedle (jarak tegak lurus maksimum ke tali busur).
    2. Menyaring konfigurasi non-degeneratif (Normalized Shannon Entropy >= 0.35 dan
       rasio ukuran klaster terkecil >= 1% ekspektasi seragam) agar bebas dari jebakan
       Silhouette semu akibat efek chaining Single/Average Linkage.
    3. Menghasilkan:
       - `elbow_k_ward`: titik siku matematis pada kurva WSS Ward.
       - `global_silhouette_best`: konfigurasi non-degeneratif dengan Silhouette tertinggi
         pada seluruh k >= 2 (pemisahan makro).
       - `selected_final_model`: konfigurasi terbaik pada wilayah sekitar/setelah titik Elbow
         (k >= elbow_k_ward) berdasarkan peringkat komposit internal
         (50% Silhouette + 30% Davies-Bouldin + 20% Calinski-Harabasz + Entropi Keseimbangan).
         Model inilah yang digunakan secara KONSISTEN sebagai Model Utama Final proyek.
    """
    ward_df = (
        tuning_df[
            (tuning_df["linkage"] == "ward") & (tuning_df["metric"] == "euclidean")
        ]
        .sort_values("n_clusters")
        .copy()
    )
    elbow_k = detect_elbow_k(
        ward_df["n_clusters"].tolist(), ward_df["wss_inertia"].tolist()
    )

    valid_df = tuning_df[~tuning_df["is_degenerate_chaining"]].copy()
    if valid_df.empty:
        valid_df = tuning_df.copy()

    global_best = valid_df.sort_values(
        by=["silhouette", "davies_bouldin"], ascending=[False, True]
    ).iloc[0]

    # Wilayah resolusi klaster >= titik Elbow WSS (murni dari geometri kurva WSS internal)
    post_elbow_pool = valid_df[valid_df["n_clusters"] >= elbow_k].copy()
    if post_elbow_pool.empty:
        post_elbow_pool = valid_df.copy()

    post_elbow_pool["rank_sil"] = post_elbow_pool["silhouette"].rank(ascending=False)
    post_elbow_pool["rank_dbi"] = post_elbow_pool["davies_bouldin"].rank(ascending=True)
    post_elbow_pool["rank_chi"] = post_elbow_pool["calinski_harabasz"].rank(
        ascending=False
    )
    post_elbow_pool["rank_ent"] = post_elbow_pool["normalized_entropy"].rank(
        ascending=False
    )
    post_elbow_pool["composite_rank"] = (
        0.45 * post_elbow_pool["rank_sil"]
        + 0.25 * post_elbow_pool["rank_dbi"]
        + 0.20 * post_elbow_pool["rank_chi"]
        + 0.10 * post_elbow_pool["rank_ent"]
    )

    selected_final = post_elbow_pool.sort_values(
        by=["composite_rank", "silhouette"], ascending=[True, False]
    ).iloc[0]

    return {
        "elbow_k_ward": int(elbow_k),
        "global_best": global_best.to_dict(),
        "selected_final": selected_final.to_dict(),
    }


def evaluate_validation_stability(
    X_train_scaled: np.ndarray,
    train_labels: np.ndarray,
    X_val_scaled: np.ndarray,
    model_type: str,
    linkage_name: str,
    metric_name: str,
    n_clusters: int,
    random_state: int = RANDOM_STATE,
) -> dict[str, object]:
    """
    Menguji konsistensi struktur klaster pada Data Validasi (20% held-out) baik untuk
    Agglomerative Hierarchical Clustering maupun Baseline K-Means secara simetris:
    1. Melatih model independen dengan konfigurasi yang sama pada X_val_scaled.
    2. Membandingkan metrik internal (Silhouette, Davies-Bouldin, WSS per sampel) antara
       Data Latih vs Data Validasi.
    3. Memetakan tiap titik X_val_scaled ke centroid klaster terdekat dari X_train_scaled,
       lalu menghitung Adjusted Rand Index (ARI) terhadap klasterisasi independen di X_val_scaled.
    """
    if model_type == "kmeans":
        val_model = KMeans(
            n_clusters=n_clusters, n_init=10, random_state=random_state
        )
        val_labels_independent = val_model.fit_predict(X_val_scaled)
        proj_metric = "euclidean"
        label_desc = f"K-Means Baseline (k={n_clusters})"
    else:
        val_model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=linkage_name,
            metric=metric_name,
        )
        val_labels_independent = val_model.fit_predict(X_val_scaled)
        proj_metric = metric_name
        label_desc = (
            f"AHC ({linkage_name.capitalize()}, {metric_name}, k={n_clusters})"
        )

    train_metrics = compute_cluster_internal_metrics(
        X_train_scaled, train_labels, silhouette_sample_size=None
    )
    val_metrics = compute_cluster_internal_metrics(
        X_val_scaled, val_labels_independent, silhouette_sample_size=None
    )

    unique_clusters = np.unique(train_labels)
    train_centroids = np.vstack(
        [X_train_scaled[train_labels == c].mean(axis=0) for c in unique_clusters]
    )
    projected_idx = pairwise_distances_argmin(
        X_val_scaled, train_centroids, metric=proj_metric
    )
    val_labels_projected = unique_clusters[projected_idx]

    stability_ari = float(
        adjusted_rand_score(val_labels_projected, val_labels_independent)
    )

    return {
        "model_description": label_desc,
        "model_type": model_type,
        "linkage": linkage_name,
        "metric": metric_name,
        "n_clusters": n_clusters,
        "train_silhouette": train_metrics["silhouette"],
        "val_silhouette": val_metrics["silhouette"],
        "silhouette_gap": round(
            abs(float(train_metrics["silhouette"]) - float(val_metrics["silhouette"])),
            5,
        ),
        "train_davies_bouldin": train_metrics["davies_bouldin"],
        "val_davies_bouldin": val_metrics["davies_bouldin"],
        "train_mean_wss_per_sample": round(
            float(train_metrics["wss_inertia"]) / len(X_train_scaled), 4
        ),
        "val_mean_wss_per_sample": round(
            float(val_metrics["wss_inertia"]) / len(X_val_scaled), 4
        ),
        "stability_ari_train_vs_val": round(stability_ari, 5),
        "val_labels_independent": val_labels_independent,
        "val_labels_projected": val_labels_projected,
    }
