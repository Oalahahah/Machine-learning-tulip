"""
Implementasi Inti Algoritma Agglomerative Hierarchical Clustering dari Nol (From Scratch)
menggunakan NumPy murni (Poin Nilai Tambah pada Panduan PjBL Bagian 6 & 8).

Mendukung keempat metode linkage yang dibandingkan dalam judul penelitian:
1. Single Linkage   : d(A, B) = min_{x in A, y in B} ||x - y||_2
2. Complete Linkage : d(A, B) = max_{x in A, y in B} ||x - y||_2
3. Average Linkage  : d(A, B) = (1 / (|A|*|B|)) * sum_{x in A, y in B} ||x - y||_2
4. Ward Linkage     : d(A, B) = sqrt((2 * |A| * |B|) / (|A| + |B|)) * ||mu_A - mu_B||_2
   (ekuivalen dengan akar pertambahan Sum of Squared Errors / Within-Cluster Variance)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from .config import LINKAGE_METHODS, RANDOM_STATE


class ScratchAgglomerativeClustering:
    """
    Implementasi Agglomerative Hierarchical Clustering (Bottom-Up) dari nol dengan NumPy.

    Dirancang agar transparan secara matematis (menggunakan rumus pembaruan jarak
    Lance-Williams / pembaruan centroid Ward) dan mudah dijelaskan baris demi baris.
    """

    def __init__(self, n_clusters: int = 7, linkage: str = "ward") -> None:
        if linkage not in ("ward", "complete", "average", "single"):
            raise ValueError(f"Metode linkage '{linkage}' tidak didukung.")
        if n_clusters < 1:
            raise ValueError("n_clusters harus >= 1.")
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_: np.ndarray | None = None
        self.linkage_matrix_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ScratchAgglomerativeClustering":
        """
        Menjalankan penggabungan klaster secara bottom-up dari N klaster singleton
        hingga tersisa 1 klaster puncak (menyimpan matriks linkage penuh seperti SciPy)
        dan mengekstrak label klaster pada saat jumlah klaster = self.n_clusters.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples = X_arr.shape[0]
        if self.n_clusters > n_samples:
            raise ValueError("n_clusters tidak boleh melebihi jumlah sampel.")

        # 1. Hitung matriks jarak Euclidean berpasangan awal (N x N)
        diff = X_arr[:, np.newaxis, :] - X_arr[np.newaxis, :, :]
        dist_matrix = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist_matrix, np.inf)

        # Status keaktifan klaster, ukuran klaster, ID pohon SciPy, dan anggota indeks sampel
        active = np.ones(n_samples, dtype=bool)
        sizes = np.ones(n_samples, dtype=np.int64)
        centroids = X_arr.copy()
        tree_ids = np.arange(n_samples, dtype=np.int64)
        members: list[list[int]] = [[i] for i in range(n_samples)]

        linkage_rows: list[list[float]] = []
        captured_groups: list[list[int]] | None = None

        if self.n_clusters == n_samples:
            captured_groups = [m.copy() for m in members]

        # 2. Iterasi penggabungan sebanyak (N - 1) langkah
        for step in range(n_samples - 1):
            # Cari pasangan klaster aktif (i, j) dengan jarak minimum
            flat_idx = int(np.argmin(dist_matrix))
            i, j = divmod(flat_idx, n_samples)
            if tree_ids[i] > tree_ids[j]:
                c1_id, c2_id = int(tree_ids[j]), int(tree_ids[i])
            else:
                c1_id, c2_id = int(tree_ids[i]), int(tree_ids[j])

            # Pastikan indeks i selalu menjadi slot penyimpan klaster gabungan baru
            if i > j:
                i, j = j, i

            merge_dist = float(dist_matrix[i, j])
            size_i, size_j = int(sizes[i]), int(sizes[j])
            new_size = size_i + size_j

            # Simpan baris matriks linkage berformat standar SciPy: [id_1, id_2, dist, count]
            linkage_rows.append([float(c1_id), float(c2_id), merge_dist, float(new_size)])

            # Simpan baris jarak lama sebelum slot j dinonaktifkan (untuk pembaruan Lance-Williams)
            old_dist_i = dist_matrix[i].copy()
            old_dist_j = dist_matrix[j].copy()

            # Perbarui centroid dan anggota klaster baru di slot i
            new_centroid = (size_i * centroids[i] + size_j * centroids[j]) / new_size
            centroids[i] = new_centroid
            members[i] = members[i] + members[j]
            sizes[i] = new_size
            tree_ids[i] = n_samples + step

            # Nonaktifkan slot j
            active[j] = False
            dist_matrix[j, :] = np.inf
            dist_matrix[:, j] = np.inf

            # 3. Pembaruan jarak vektorisasi (rumus rekurensi Lance-Williams & centroid Ward)
            active_others = np.where(active)[0]
            active_others = active_others[active_others != i]

            if len(active_others) > 0:
                d_ik = old_dist_i[active_others]
                d_jk = old_dist_j[active_others]

                if self.linkage == "single":
                    d_new = np.minimum(d_ik, d_jk)
                elif self.linkage == "complete":
                    d_new = np.maximum(d_ik, d_jk)
                elif self.linkage == "average":
                    d_new = (size_i * d_ik + size_j * d_jk) / new_size
                else:  # ward
                    sizes_k = sizes[active_others].astype(np.float64)
                    factor = np.sqrt((2.0 * new_size * sizes_k) / (new_size + sizes_k))
                    centroid_dists = np.linalg.norm(
                        centroids[active_others] - centroids[i], axis=1
                    )
                    d_new = factor * centroid_dists

                dist_matrix[i, active_others] = d_new
                dist_matrix[active_others, i] = d_new

            current_n_clusters = n_samples - 1 - step
            if current_n_clusters == self.n_clusters:
                captured_groups = [members[idx].copy() for idx in np.where(active)[0]]

        self.linkage_matrix_ = np.asarray(linkage_rows, dtype=np.float64)

        labels = np.zeros(n_samples, dtype=np.int64)
        if captured_groups is not None:
            for cluster_idx, sample_indices in enumerate(captured_groups):
                labels[sample_indices] = cluster_idx
        self.labels_ = labels
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Menjalankan fit dan langsung mengembalikan array label klaster."""
        self.fit(X)
        assert self.labels_ is not None
        return self.labels_


def verify_scratch_vs_library(
    X_scaled: np.ndarray,
    sample_size: int = 250,
    n_clusters: int = 7,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Memverifikasi kesesuaian hasil ScratchAgglomerativeClustering (NumPy) terhadap
    implementasi pustaka scikit-learn pada subsample terkontrol untuk keempat linkage.
    """
    rng = np.random.default_rng(random_state)
    n_pick = min(sample_size, X_scaled.shape[0])
    idx = rng.choice(X_scaled.shape[0], size=n_pick, replace=False)
    X_sub = X_scaled[idx]

    records: list[dict[str, object]] = []
    for linkage_name in LINKAGE_METHODS:
        scratch_model = ScratchAgglomerativeClustering(
            n_clusters=n_clusters, linkage=linkage_name
        ).fit(X_sub)
        lib_model = AgglomerativeClustering(
            n_clusters=n_clusters, linkage=linkage_name, metric="euclidean"
        ).fit(X_sub)

        ari = float(adjusted_rand_score(lib_model.labels_, scratch_model.labels_))
        records.append(
            {
                "linkage": linkage_name,
                "n_subsample": n_pick,
                "n_clusters": n_clusters,
                "ari_scratch_vs_sklearn": round(ari, 6),
                "is_exact_match": bool(np.isclose(ari, 1.0, atol=1e-6)),
            }
        )

    return pd.DataFrame(records)
