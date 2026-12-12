"""
Modul visualisasi untuk menghasilkan seluruh grafik EDA, perbandingan Dendrogram
keempat metode linkage (bebas RecursionError pada rantai Single Linkage dalam),
kurva Elbow WSS/Inertia, kurva penyetelan hiperparameter, analisis Silhouette,
profil morfologi klaster, dan matriks kontingensi post-hoc.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples

from .config import FIGURES_DIR, LINKAGE_METHODS, RANDOM_STATE

sns.set_theme(style="whitegrid", context="notebook")


@contextmanager
def safe_dendrogram_recursion(n_merges: int):
    """
    Meningkatkan batas rekursi Python sementara saat merender dendrogram SciPy.
    Pada Single Linkage dengan efek chaining ekstrem (N > 10.000), kedalaman pohon biner
    dapat mendekati N level sehingga melampaui batas bawaan Python (1.000).
    """
    old_limit = sys.getrecursionlimit()
    needed_limit = max(old_limit, int(n_merges * 3 + 5000))
    sys.setrecursionlimit(needed_limit)
    try:
        yield
    finally:
        sys.setrecursionlimit(old_limit)


def _finalize_fig(
    fig: plt.Figure, save_path: Path | None = None, close_fig: bool = True
) -> plt.Figure:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    if close_fig:
        plt.close(fig)
    return fig


def plot_eda_distributions_and_outliers(
    X: pd.DataFrame,
    save_path: Path | None = FIGURES_DIR / "01_eda_distributions_outliers.png",
    close_fig: bool = True,
) -> plt.Figure:
    """Visualisasi boxplot terstandarisasi Z-score untuk melihat sebaran & pencilan 16 fitur."""
    X_z = (X - X.mean()) / X.std()
    melted = X_z.melt(var_name="Fitur Morfologi", value_name="Skor-Z (Standar)")

    fig, axes = plt.subplots(
        1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    sns.boxplot(
        data=melted,
        y="Fitur Morfologi",
        x="Skor-Z (Standar)",
        ax=axes[0],
        palette="viridis",
        hue="Fitur Morfologi",
        legend=False,
        fliersize=2.0,
        linewidth=1.0,
    )
    axes[0].set_title(
        "A. Sebaran & Pencilan (Outlier) 16 Fitur Morfologi (Skala Z-Score)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].axvline(0, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.8)

    ranges_df = pd.DataFrame(
        {
            "Fitur": X.columns,
            "Rentang (Max - Min)": (X.max() - X.min()).values,
        }
    ).sort_values("Rentang (Max - Min)", ascending=True)

    axes[1].barh(
        ranges_df["Fitur"],
        ranges_df["Rentang (Max - Min)"],
        color="#2b5c8f",
        alpha=0.88,
    )
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Rentang Nilai Asli: Max - Min (Skala Log10)")
    axes[1].set_title(
        "B. Ketimpangan Skala Satuan Antar Fitur (Alasan Wajib Robust/Standard Scaling)",
        fontsize=12,
        fontweight="bold",
    )

    fig.suptitle(
        "Exploratory Data Analysis (EDA): Distribusi, Pencilan, dan Ketimpangan Skala Fitur",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _finalize_fig(fig, save_path, close_fig)


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    save_path: Path | None = FIGURES_DIR / "02_eda_correlation_heatmap.png",
    close_fig: bool = True,
) -> plt.Figure:
    """Visualisasi matriks korelasi Pearson antar 16 fitur morfologi."""
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8, "label": "Koefisien Korelasi Pearson (r)"},
        ax=ax,
    )
    ax.set_title(
        "Matriks Korelasi Pearson 16 Fitur Morfologi Kacang Kering\n"
        "(Menunjukkan Blok Multikolinearitas Dimensi Ukuran vs Faktor Bentuk)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    return _finalize_fig(fig, save_path, close_fig)


def plot_unlabeled_pca_exploration(
    X_scaled: np.ndarray,
    save_path: Path | None = FIGURES_DIR / "03_eda_pca_unlabeled.png",
    close_fig: bool = True,
) -> plt.Figure:
    """Proyeksi 2D PCA tanpa label untuk mengamati kecenderungan pengelompokan alami."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_ * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    axes[0].scatter(
        coords[:, 0],
        coords[:, 1],
        s=7,
        alpha=0.35,
        color="#1f77b4",
        edgecolors="none",
    )
    axes[0].set_xlabel(f"PC1 ({evr[0]:.2f}% Varians)")
    axes[0].set_ylabel(f"PC2 ({evr[1]:.2f}% Varians)")
    axes[0].set_title(
        "A. Sebaran Titik Data Tanpa Label di Ruang PCA 2D",
        fontsize=11.5,
        fontweight="bold",
    )

    # Subsample deterministik maks 3.000 titik untuk estimasi kontur KDE 2D yang cepat & mulus
    rng = np.random.default_rng(RANDOM_STATE)
    if len(coords) > 3000:
        kde_idx = rng.choice(len(coords), size=3000, replace=False)
        kde_coords = coords[kde_idx]
    else:
        kde_coords = coords

    sns.kdeplot(
        x=kde_coords[:, 0],
        y=kde_coords[:, 1],
        fill=True,
        cmap="mako",
        levels=14,
        thresh=0.03,
        ax=axes[1],
    )
    axes[1].set_xlabel(f"PC1 ({evr[0]:.2f}% Varians)")
    axes[1].set_ylabel(f"PC2 ({evr[1]:.2f}% Varians)")
    axes[1].set_title(
        "B. Kontur Kepadatan (Density Modes) Morfologi Alami",
        fontsize=11.5,
        fontweight="bold",
    )

    fig.suptitle(
        f"Eksplorasi Struktur Alami Tanpa Label (Total Varians 2 Komponen Utama = {evr.sum():.2f}%)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _finalize_fig(fig, save_path, close_fig)


def plot_dendrogram_comparison(
    linkage_matrices: dict[str, np.ndarray],
    cpcc_df: pd.DataFrame,
    target_k: int,
    truncate_p: int = 28,
    save_path: Path | None = FIGURES_DIR / "04_dendrogram_comparison_4linkages.png",
    close_fig: bool = True,
) -> plt.Figure:
    """
    Membandingkan Truncated Dendrogram untuk Ward, Complete, Average, dan Single Linkage.
    Menggunakan show_contracted=False dan safe_dendrogram_recursion untuk mencegah
    RecursionError pada pohon rantai (caterpillar tree) Single Linkage.
    """
    cpcc_lookup = dict(zip(cpcc_df["linkage"], cpcc_df["cophenetic_correlation"]))

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes_flat = axes.ravel()

    titles = {
        "ward": "Ward Linkage (Skala Tinggi: Delta-SSE*, Tidak Sebanding CPCC)",
        "complete": "Complete Linkage (Jarak Maksimum Ultrametrik)",
        "average": "Average Linkage / UPGMA (Jarak Rata-Rata Ultrametrik)",
        "single": "Single Linkage (Jarak Minimum — Efek Chaining Ekstrem)",
    }

    max_merges = max(len(Z) for Z in linkage_matrices.values())
    with safe_dendrogram_recursion(max_merges):
        for ax, method in zip(axes_flat, LINKAGE_METHODS):
            Z = linkage_matrices[method]
            h_upper = float(Z[-(target_k - 1), 2])
            h_lower = float(Z[-target_k, 2])
            cut_height = 0.5 * (h_upper + h_lower)

            dendrogram(
                Z,
                truncate_mode="lastp",
                p=truncate_p,
                color_threshold=cut_height,
                above_threshold_color="#636e72",
                leaf_rotation=90.0,
                leaf_font_size=8.0,
                show_contracted=False,
                ax=ax,
            )
            ax.axhline(
                cut_height,
                color="#d63031",
                linestyle="--",
                linewidth=1.6,
                label=f"Ambang Potong k={target_k} (h={cut_height:.2f})",
            )
            cpcc_val = cpcc_lookup.get(method, np.nan)
            cpcc_note = (
                f"CPCC = {cpcc_val:.4f} (*skala Delta-SSE)"
                if method == "ward"
                else f"CPCC = {cpcc_val:.4f}"
            )
            ax.set_title(
                f"{titles.get(method, method)}\n{cpcc_note}",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xlabel(f"Simpul Klaster Terpangkas ({truncate_p} Cabang Teratas)")
            ax.set_ylabel(
                "Akar Delta-SSE" if method == "ward" else "Jarak Penggabungan"
            )
            ax.legend(loc="upper right", fontsize=9)

    fig.suptitle(
        f"Perbandingan Struktur Dendrogram Empat Metode Linkage (Garis Potong Hasil Tuning k = {target_k})",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _finalize_fig(fig, save_path, close_fig)


def plot_elbow_wss_comparison(
    ahc_tuning_df: pd.DataFrame,
    kmeans_df: pd.DataFrame,
    elbow_k: int,
    save_path: Path | None = FIGURES_DIR / "05a_elbow_wss_curve.png",
    close_fig: bool = True,
) -> plt.Figure:
    """
    Visualisasi khusus Kurva Elbow Within-Cluster Sum of Squares (WSS / SSE / Inertia)
    untuk keempat metode linkage AHC dibandingkan dengan Baseline K-Means (Syarat Bagian 6 Poin 8 PDF).
    """
    euc_ahc = ahc_tuning_df[ahc_tuning_df["metric"] == "euclidean"].copy()
    euc_ahc["Metode"] = euc_ahc["linkage"].str.capitalize() + " Linkage (AHC)"

    km_copy = kmeans_df.copy()
    km_copy["Metode"] = "K-Means (Baseline)"

    combined = pd.concat(
        [
            euc_ahc[["Metode", "n_clusters", "wss_inertia"]],
            km_copy[["Metode", "n_clusters", "wss_inertia"]],
        ],
        ignore_index=True,
    )

    palette = {
        "Ward Linkage (AHC)": "#1f77b4",
        "Complete Linkage (AHC)": "#2ca02c",
        "Average Linkage (AHC)": "#ff7f0e",
        "Single Linkage (AHC)": "#d62728",
        "K-Means (Baseline)": "#9467bd",
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    sns.lineplot(
        data=combined,
        x="n_clusters",
        y="wss_inertia",
        hue="Metode",
        style="Metode",
        markers=True,
        dashes=False,
        linewidth=2.3,
        palette=palette,
        ax=axes[0],
    )
    axes[0].axvline(
        elbow_k,
        color="#d63031",
        linestyle="--",
        linewidth=1.8,
        label=f"Titik Elbow Kneedle (k = {elbow_k})",
    )
    axes[0].set_title(
        "A. Kurva Elbow WSS / Inertia (AHC 4 Linkage vs Baseline K-Means)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Jumlah Klaster (k)")
    axes[0].set_ylabel("Within-Cluster Sum of Squares (WSS / Inertia)")
    axes[0].set_xticks(sorted(combined["n_clusters"].unique()))
    axes[0].legend(loc="best", fontsize=9)

    # Panel B: Fokus perbandingan dekat Ward vs K-Means beserta % penurunan WSS marginal Ward
    ward_sub = (
        euc_ahc[euc_ahc["linkage"] == "ward"].sort_values("n_clusters").copy()
    )
    km_sub = km_copy.sort_values("n_clusters").copy()

    axes[1].plot(
        ward_sub["n_clusters"],
        ward_sub["wss_inertia"],
        marker="o",
        linewidth=2.4,
        color="#1f77b4",
        label="Ward Linkage WSS",
    )
    axes[1].plot(
        km_sub["n_clusters"],
        km_sub["wss_inertia"],
        marker="s",
        linewidth=2.4,
        linestyle="--",
        color="#9467bd",
        label="K-Means Inertia (Baseline)",
    )
    elbow_wss = float(
        ward_sub.loc[ward_sub["n_clusters"] == elbow_k, "wss_inertia"].iloc[0]
    )
    axes[1].scatter(
        [elbow_k],
        [elbow_wss],
        s=160,
        color="#d63031",
        zorder=5,
        label=f"Siku Optimal Ward (k={elbow_k})",
    )
    axes[1].axvline(elbow_k, color="#d63031", linestyle=":", linewidth=1.6)
    axes[1].set_title(
        "B. Zoom Kurva Elbow: Ward Linkage vs K-Means Baseline",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel("Jumlah Klaster (k)")
    axes[1].set_ylabel("Within-Cluster Sum of Squares (WSS / Inertia)")
    axes[1].set_xticks(sorted(ward_sub["n_clusters"].unique()))
    axes[1].legend(loc="upper right", fontsize=9.5)

    fig.suptitle(
        f"Evaluasi Metode Elbow (WSS / Inertia) — Deteksi Titik Siku Matematis pada k = {elbow_k}",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _finalize_fig(fig, save_path, close_fig)


def plot_linkage_and_baseline_metrics(
    ahc_tuning_df: pd.DataFrame,
    kmeans_df: pd.DataFrame,
    save_path: Path | None = FIGURES_DIR / "05_linkage_metrics_across_k.png",
    close_fig: bool = True,
) -> plt.Figure:
    """Membandingkan keempat metode linkage (jarak Euclidean) vs Baseline K-Means pada k=2..10."""
    euc_ahc = ahc_tuning_df[ahc_tuning_df["metric"] == "euclidean"].copy()
    euc_ahc["Metode"] = euc_ahc["linkage"].str.capitalize() + " Linkage"

    km_copy = kmeans_df.copy()
    km_copy["Metode"] = "K-Means (Baseline)"

    cols = [
        "Metode",
        "n_clusters",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "normalized_entropy",
    ]
    combined = pd.concat([euc_ahc[cols], km_copy[cols]], ignore_index=True)

    palette = {
        "Ward Linkage": "#1f77b4",
        "Complete Linkage": "#2ca02c",
        "Average Linkage": "#ff7f0e",
        "Single Linkage": "#d62728",
        "K-Means (Baseline)": "#9467bd",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    sns.lineplot(
        data=combined,
        x="n_clusters",
        y="silhouette",
        hue="Metode",
        style="Metode",
        markers=True,
        dashes=False,
        linewidth=2.2,
        palette=palette,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title(
        "A. Silhouette Score vs Jumlah Klaster k (Lebih Tinggi Lebih Baik)",
        fontweight="bold",
    )
    axes[0, 0].set_xlabel("Jumlah Klaster (k)")
    axes[0, 0].set_ylabel("Silhouette Score")

    sns.lineplot(
        data=combined,
        x="n_clusters",
        y="davies_bouldin",
        hue="Metode",
        style="Metode",
        markers=True,
        dashes=False,
        linewidth=2.2,
        palette=palette,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title(
        "B. Davies-Bouldin Index vs Jumlah Klaster k (Lebih Rendah Lebih Baik)",
        fontweight="bold",
    )
    axes[0, 1].set_xlabel("Jumlah Klaster (k)")
    axes[0, 1].set_ylabel("Davies-Bouldin Index")

    sns.lineplot(
        data=combined,
        x="n_clusters",
        y="calinski_harabasz",
        hue="Metode",
        style="Metode",
        markers=True,
        dashes=False,
        linewidth=2.2,
        palette=palette,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title(
        "C. Calinski-Harabasz Index vs Jumlah Klaster k (Lebih Tinggi Lebih Baik)",
        fontweight="bold",
    )
    axes[1, 0].set_xlabel("Jumlah Klaster (k)")
    axes[1, 0].set_ylabel("Calinski-Harabasz Score")

    sns.lineplot(
        data=combined,
        x="n_clusters",
        y="normalized_entropy",
        hue="Metode",
        style="Metode",
        markers=True,
        dashes=False,
        linewidth=2.2,
        palette=palette,
        ax=axes[1, 1],
    )
    axes[1, 1].axhline(
        0.35,
        color="#c0392b",
        linestyle=":",
        linewidth=1.6,
        label="Ambang Minimum Entropi Non-Chaining (0.35)",
    )
    axes[1, 1].set_title(
        "D. Entropi Keseimbangan Klaster (H_norm) — Deteksi Efek Chaining",
        fontweight="bold",
    )
    axes[1, 1].set_xlabel("Jumlah Klaster (k)")
    axes[1, 1].set_ylabel("Normalized Shannon Entropy [0..1]")

    for ax in axes.ravel():
        ax.set_xticks(sorted(combined["n_clusters"].unique()))

    fig.suptitle(
        "Evaluasi Komparatif Metode Linkage Agglomerative Clustering vs Baseline K-Means",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _finalize_fig(fig, save_path, close_fig)


def plot_tuning_heatmap(
    ahc_tuning_df: pd.DataFrame,
    save_path: Path | None = FIGURES_DIR / "06_tuning_heatmap_linkage_metric.png",
    close_fig: bool = True,
) -> plt.Figure:
    """Heatmap hasil Grid Search kombinasi (linkage + metric) terhadap jumlah klaster k."""
    df = ahc_tuning_df.copy()
    df["Konfigurasi"] = (
        df["linkage"].str.capitalize() + " + " + df["metric"].str.capitalize()
    )

    piv_sil = df.pivot(
        index="Konfigurasi", columns="n_clusters", values="silhouette"
    )
    piv_dbi = df.pivot(
        index="Konfigurasi", columns="n_clusters", values="davies_bouldin"
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    sns.heatmap(
        piv_sil,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        ax=axes[0],
        cbar_kws={"label": "Silhouette Score"},
    )
    axes[0].set_title(
        "A. Ruang Pencarian Hyperparameter: Silhouette Score",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Jumlah Klaster (n_clusters = k)")
    axes[0].set_ylabel("Kombinasi Linkage & Metrik Jarak")

    sns.heatmap(
        piv_dbi,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd_r",
        ax=axes[1],
        cbar_kws={"label": "Davies-Bouldin Index"},
    )
    axes[1].set_title(
        "B. Ruang Pencarian Hyperparameter: Davies-Bouldin Index",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel("Jumlah Klaster (n_clusters = k)")
    axes[1].set_ylabel("")

    fig.suptitle(
        "Hasil Grid Search Hiperparameter Agglomerative Hierarchical Clustering",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _finalize_fig(fig, save_path, close_fig)


def plot_silhouette_and_pca_clusters(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    title_suffix: str,
    save_path: Path | None = FIGURES_DIR / "07_silhouette_analysis_best_ahc.png",
    close_fig: bool = True,
) -> plt.Figure:
    """Plot pisau Silhouette per klaster bersanding dengan visualisasi klaster di ruang PCA 2D."""
    sil_vals = silhouette_samples(X_scaled, labels)
    avg_sil = float(np.mean(sil_vals))
    unique_clusters = np.unique(labels)
    n_clusters = len(unique_clusters)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_ * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.5))

    y_lower = 15
    palette = sns.color_palette("tab10", max(n_clusters, 3))

    for idx, c in enumerate(unique_clusters):
        c_sil = np.sort(sil_vals[labels == c])
        size_c = c_sil.shape[0]
        y_upper = y_lower + size_c
        color = palette[idx]

        axes[0].fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            c_sil,
            facecolor=color,
            edgecolor=color,
            alpha=0.82,
        )
        axes[0].text(
            -0.07, y_lower + 0.45 * size_c, f"C{c} (n={size_c})", fontsize=9
        )
        y_lower = y_upper + 15

    axes[0].axvline(
        avg_sil,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Rata-rata Silhouette = {avg_sil:.4f}",
    )
    axes[0].set_title(
        "A. Distribusi Nilai Silhouette per Klaster",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Koefisien Silhouette Individu")
    axes[0].set_ylabel("Klaster & Urutan Sampel")
    axes[0].set_yticks([])
    axes[0].set_xlim([-0.20, 1.0])
    axes[0].legend(loc="lower right")

    for idx, c in enumerate(unique_clusters):
        mask = labels == c
        axes[1].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=11,
            alpha=0.55,
            color=palette[idx],
            label=f"Klaster {c} (n={int(mask.sum())})",
        )
        centroid_2d = coords[mask].mean(axis=0)
        axes[1].scatter(
            centroid_2d[0],
            centroid_2d[1],
            s=150,
            color=palette[idx],
            edgecolors="black",
            marker="X",
            linewidths=1.3,
        )

    axes[1].set_title(
        "B. Pemisahan Klaster pada Proyeksi PCA 2D (Tanda X = Pusat Klaster)",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel(f"PC1 ({evr[0]:.2f}% Varians)")
    axes[1].set_ylabel(f"PC2 ({evr[1]:.2f}% Varians)")
    axes[1].legend(loc="best", fontsize=8.5, markerscale=1.4)

    fig.suptitle(
        f"Evaluasi Struktur Klaster Model Terpilih Hasil Tuning: {title_suffix}",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _finalize_fig(fig, save_path, close_fig)


def plot_cluster_morphology_profiles(
    profile_z_df: pd.DataFrame,
    feature_importance_df: pd.DataFrame,
    feature_names: list[str],
    save_path: Path | None = FIGURES_DIR / "08_cluster_morphology_profiles.png",
    close_fig: bool = True,
) -> plt.Figure:
    """Visualisasi profil Z-score tiap klaster dan daya pembeda fitur (Eta-Squared)."""
    fig, axes = plt.subplots(
        1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    z_matrix = profile_z_df[feature_names].T
    z_matrix.columns = [
        f"C{idx}\n({int(profile_z_df.loc[idx, 'Count'])})"
        for idx in profile_z_df.index
    ]

    sns.heatmap(
        z_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-2.5,
        vmax=2.5,
        linewidths=0.5,
        cbar_kws={"label": "Rata-rata Z-Score Populasi"},
        ax=axes[0],
    )
    axes[0].set_title(
        "A. Profil Morfologi Tiap Klaster (Rata-rata Z-Score Populasi)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Klaster (Jumlah Anggota)")
    axes[0].set_ylabel("Fitur Morfologi")

    imp_sorted = feature_importance_df.sort_values("eta_squared", ascending=True)
    axes[1].barh(
        imp_sorted["feature"],
        imp_sorted["eta_squared"],
        color="#2a9d8f",
        alpha=0.9,
    )
    for y_idx, val in enumerate(imp_sorted["eta_squared"]):
        axes[1].text(val + 0.01, y_idx, f"{val:.3f}", va="center", fontsize=8.5)
    axes[1].set_xlim(0, 1.08)
    axes[1].set_xlabel("Proporsi Varians Terjelaskan Antar Klaster (Eta-Squared)")
    axes[1].set_title(
        "B. Kontribusi Daya Pembeda Fitur Morfologi (ANOVA Eta-Squared)",
        fontsize=12,
        fontweight="bold",
    )

    fig.suptitle(
        "Interpretasi Profil Morfologi Klaster & Pentingnya Fitur Pembeda",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _finalize_fig(fig, save_path, close_fig)


def plot_posthoc_variety_comparison(
    contingency_row_pct: pd.DataFrame,
    X_scaled: np.ndarray,
    y_ref: pd.Series,
    model_label: str = "",
    save_path: Path | None = FIGURES_DIR / "09_posthoc_variety_contingency.png",
    close_fig: bool = True,
) -> plt.Figure:
    """Visualisasi analisis post-hoc: distribusi 7 varietas asli ke dalam klaster morfologi."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_ * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))

    sns.heatmap(
        contingency_row_pct,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0.0,
        vmax=100.0,
        linewidths=0.5,
        cbar_kws={"label": "Persentase Varietas di Klaster (%)"},
        ax=axes[0],
    )
    axes[0].set_title(
        f"A. Matriks Kontingensi Post-Hoc (% per Varietas Asli)\n{model_label}",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Klaster Morfologi Hasil AHC")
    axes[0].set_ylabel("Varietas Kacang Terdaftar (Ground Truth Post-Hoc)")

    varieties = sorted(y_ref.unique())
    palette = sns.color_palette("husl", len(varieties))
    for var_name, color in zip(varieties, palette):
        mask = (y_ref == var_name).to_numpy()
        axes[1].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=10,
            alpha=0.5,
            color=color,
            label=f"{var_name} (n={int(mask.sum())})",
        )

    axes[1].set_title(
        "B. Posisi 7 Varietas Asli di Ruang PCA 2D (Bukti Tumpang-Tindih Alami)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_xlabel(f"PC1 ({evr[0]:.2f}% Varians)")
    axes[1].set_ylabel(f"PC2 ({evr[1]:.2f}% Varians)")
    axes[1].legend(loc="best", fontsize=8.5, markerscale=1.4)

    fig.suptitle(
        "Evaluasi Eksternal Post-Hoc & Analisis Kesalahan Tumpang-Tindih Morfologi",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _finalize_fig(fig, save_path, close_fig)
