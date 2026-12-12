"""
Modul visualisasi untuk menghasilkan seluruh grafik EDA, perbandingan Dendrogram
keempat metode linkage, kurva penyetelan hiperparameter, analisis Silhouette,
profil morfologi klaster, dan matriks kontingensi post-hoc.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples

from .config import FIGURES_DIR, LINKAGE_METHODS, RANDOM_STATE

sns.set_theme(style="whitegrid", context="notebook")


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

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.35, 1.0]})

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

    # Panel B: Perbandingan rentang nilai asli (log-scale) untuk menunjukkan ketimpangan skala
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
        "B. Ketimpangan Skala Satuan Antar Fitur (Alasan Wajib Scaling)",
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

    sns.kdeplot(
        x=coords[:, 0],
        y=coords[:, 1],
        fill=True,
        cmap="mako",
        levels=18,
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
    target_k: int = 7,
    truncate_p: int = 28,
    save_path: Path | None = FIGURES_DIR / "04_dendrogram_comparison_4linkages.png",
    close_fig: bool = True,
) -> plt.Figure:
    """Membandingkan Truncated Dendrogram untuk Ward, Complete, Average, dan Single Linkage."""
    cpcc_lookup = dict(
        zip(cpcc_df["linkage"], cpcc_df["cophenetic_correlation"])
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes_flat = axes.ravel()

    titles = {
        "ward": "Ward Linkage (Minimasi Varians Intra-Klaster)",
        "complete": "Complete Linkage (Jarak Maksimum Antar Anggota)",
        "average": "Average Linkage / UPGMA (Jarak Rata-Rata)",
        "single": "Single Linkage (Jarak Minimum - Efek Chaining)",
    }

    for ax, method in zip(axes_flat, LINKAGE_METHODS):
        Z = linkage_matrices[method]
        # Ambang potong tepat untuk menghasilkan target_k klaster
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
            show_contracted=True,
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
        ax.set_title(
            f"{titles.get(method, method)}\nCPCC = {cpcc_val:.4f}",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.set_xlabel(f"Simpul Klaster Terpangkas ({truncate_p} Cabang Teratas)")
        ax.set_ylabel("Jarak Penggabungan (Merge Distance)")
        ax.legend(loc="upper right", fontsize=9)

    fig.suptitle(
        f"Perbandingan Struktur Dendrogram Empat Metode Linkage (Garis Potong pada k = {target_k})",
        fontsize=14,
        fontweight="bold",
        y=1.01,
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

    combined = pd.concat(
        [
            euc_ahc[
                [
                    "Metode",
                    "n_clusters",
                    "silhouette",
                    "davies_bouldin",
                    "calinski_harabasz",
                    "max_cluster_pct",
                ]
            ],
            km_copy[
                [
                    "Metode",
                    "n_clusters",
                    "silhouette",
                    "davies_bouldin",
                    "calinski_harabasz",
                    "max_cluster_pct",
                ]
            ],
        ],
        ignore_index=True,
    )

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
        y="max_cluster_pct",
        hue="Metode",
        style="Metode",
        markers=True,
        dashes=False,
        linewidth=2.2,
        palette=palette,
        ax=axes[1, 1],
    )
    axes[1, 1].axhline(
        85.0,
        color="#c0392b",
        linestyle=":",
        linewidth=1.5,
        label="Batas Chaining (>85% di 1 klaster)",
    )
    axes[1, 1].set_title(
        "D. Proporsi Klaster Terbesar (%) — Bukti Efek Chaining Single Linkage",
        fontweight="bold",
    )
    axes[1, 1].set_xlabel("Jumlah Klaster (k)")
    axes[1, 1].set_ylabel("Ukuran Klaster Terbesar (% Data)")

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
    df["Konfigurasi"] = df["linkage"].str.capitalize() + " + " + df["metric"].str.capitalize()

    piv_sil = df.pivot(index="Konfigurasi", columns="n_clusters", values="silhouette")
    piv_dbi = df.pivot(index="Konfigurasi", columns="n_clusters", values="davies_bouldin")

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
    cmap = cm.get_cmap("tab10", max(n_clusters, 3))

    for idx, c in enumerate(unique_clusters):
        c_sil = np.sort(sil_vals[labels == c])
        size_c = c_sil.shape[0]
        y_upper = y_lower + size_c
        color = cmap(idx)

        axes[0].fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            c_sil,
            facecolor=color,
            edgecolor=color,
            alpha=0.82,
        )
        axes[0].text(-0.06, y_lower + 0.45 * size_c, f"C{c} (n={size_c})", fontsize=9)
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
    axes[0].set_xlim([-0.18, 1.0])
    axes[0].legend(loc="lower right")

    for idx, c in enumerate(unique_clusters):
        mask = labels == c
        axes[1].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=11,
            alpha=0.55,
            color=cmap(idx),
            label=f"Klaster {c} (n={int(mask.sum())})",
        )
        centroid_2d = coords[mask].mean(axis=0)
        axes[1].scatter(
            centroid_2d[0],
            centroid_2d[1],
            s=150,
            color=cmap(idx),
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
        f"Evaluasi Struktur Klaster Model Utama: {title_suffix}",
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
        cbar_kws={"label": "Rata-rata Z-Score Klaster"},
        ax=axes[0],
    )
    axes[0].set_title(
        "A. Profil Morfologi Tiap Klaster (Rata-rata Z-Score Fitur)",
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
    axes[1].set_xlim(0, 1.05)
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
        "A. Matriks Kontingensi Post-Hoc (% Baris per Varietas Asli)",
        fontsize=12,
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
        fontsize=12,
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
