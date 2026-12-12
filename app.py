"""
Aplikasi Demo Interaktif Streamlit (Poin Nilai Tambah & Demonstrasi Live Presentasi)
Judul: Pengelompokan Varietas Kacang Kering Berdasarkan Fitur Morfologi Menggunakan
       Agglomerative Hierarchical Clustering dengan Perbandingan Metode Linkage.

Cara menjalankan:
    streamlit run app.py
"""

from __future__ import annotations

import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage as scipy_linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances_argmin

from src.config import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    LINKAGE_METHODS,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)
from src.data_loader import load_dry_bean_dataset, split_features_and_reference
from src.modeling import compute_cluster_internal_metrics
from src.preprocessing import deduplicate_dataset, prepare_train_validation_split
from src.scratch_ahc import verify_scratch_vs_library

st.set_page_config(
    page_title="AHC Dry Bean Clustering — Metode 11",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Memuat dan menyiapkan Dry Bean Dataset...")
def get_cached_dataset():
    df_raw = load_dry_bean_dataset(prefer_arff=True)
    df_clean, n_dup = deduplicate_dataset(df_raw)
    X_clean, y_ref = split_features_and_reference(df_clean)
    split = prepare_train_validation_split(
        X_clean,
        y_ref,
        test_size=0.20,
        scaler_name="standard",
        use_non_redundant_features=False,
        random_state=RANDOM_STATE,
    )
    return df_raw, df_clean, n_dup, split


def load_saved_summary() -> dict | None:
    summary_path = MODELS_DIR / "experiment_summary.json"
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main() -> None:
    st.title(
        "Pengelompokan Varietas Kacang Kering Berdasarkan Fitur Morfologi "
        "Menggunakan Agglomerative Hierarchical Clustering"
    )
    st.caption(
        "Tugas PjBL Machine Learning — Metode 11 (Hierarchical Clustering) | "
        "Perbandingan Metode Linkage (Ward, Complete, Average, Single) vs Baseline K-Means | "
        f"Reproducible (RANDOM_STATE = {RANDOM_STATE})"
    )

    df_raw, df_clean, n_dup, split = get_cached_dataset()
    summary = load_saved_summary()

    # Ringkasan kartu metrik atas
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Observasi Awal", f"{len(df_raw):,}")
    c2.metric("Data Bersih (-Duplikat)", f"{len(df_clean):,}", f"-{n_dup} duplikat")
    c3.metric("Fitur Morfologi", f"{len(FEATURE_COLUMNS)} Fitur")
    c4.metric("Data Latih (80%)", f"{len(split.X_train_raw):,}")
    c5.metric("Data Validasi (20%)", f"{len(split.X_val_raw):,}")

    # Kontrol Sidebar untuk Eksperimen Live
    st.sidebar.header("Parameter Demonstrasi Live")
    live_linkage = st.sidebar.selectbox(
        "Pilih Metode Linkage:",
        options=LINKAGE_METHODS,
        index=0,
        format_func=lambda x: x.capitalize() + " Linkage",
    )

    if live_linkage == "ward":
        live_metric = "euclidean"
        st.sidebar.info(
            "Catatan Teori: Metode **Ward** meminimalkan varians intra-klaster (SSE), "
            "sehingga secara matematis hanya terdefinisi pada jarak **Euclidean**."
        )
    else:
        live_metric = st.sidebar.selectbox(
            "Pilih Metrik Jarak:",
            options=["euclidean", "manhattan", "cosine"],
            index=0,
        )

    live_k = st.sidebar.slider(
        "Jumlah Klaster (n_clusters = k):", min_value=2, max_value=10, value=7, step=1
    )
    live_sample_n = st.sidebar.select_slider(
        "Ukuran Sampel Simulasi Live:",
        options=[500, 1000, 2000, 4000, len(split.X_train_scaled)],
        value=1500 if 1500 in [500, 1000, 2000] else 1000,
    )
    truncate_p = st.sidebar.slider(
        "Jumlah Cabang Dendrogram (lastp):", min_value=12, max_value=50, value=25
    )

    tabs = st.tabs(
        [
            "1. Eksperimen Live & Dendrogram",
            "2. EDA & Multikolinearitas",
            "3. Hasil Tuning & Baseline K-Means",
            "4. Profil Morfologi & Simulator Biji",
            "5. Stabilitas & Evaluasi Post-Hoc",
        ]
    )

    # TAB 1: EKSPERIMEN LIVE
    with tabs[0]:
        st.subheader(
            f"Simulasi Langsung: {live_linkage.capitalize()} Linkage "
            f"({live_metric.capitalize()}, k = {live_k}, n = {live_sample_n:,})"
        )

        rng = np.random.default_rng(RANDOM_STATE)
        if live_sample_n < len(split.X_train_scaled):
            idx = np.sort(
                rng.choice(len(split.X_train_scaled), size=live_sample_n, replace=False)
            )
            X_live = split.X_train_scaled[idx]
        else:
            X_live = split.X_train_scaled

        model_live = AgglomerativeClustering(
            n_clusters=live_k, linkage=live_linkage, metric=live_metric
        )
        labels_live = model_live.fit_predict(X_live)
        metrics_live = compute_cluster_internal_metrics(X_live, labels_live)

        km_live = KMeans(n_clusters=live_k, n_init=10, random_state=RANDOM_STATE)
        km_labels_live = km_live.fit_predict(X_live)
        km_metrics_live = compute_cluster_internal_metrics(X_live, km_labels_live)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Silhouette Score (AHC)",
            f"{metrics_live['silhouette']:.4f}",
            delta=f"{metrics_live['silhouette'] - km_metrics_live['silhouette']:+.4f} vs K-Means",
        )
        m2.metric(
            "Davies-Bouldin Index (Rendah = Baik)",
            f"{metrics_live['davies_bouldin']:.4f}",
            delta=f"{metrics_live['davies_bouldin'] - km_metrics_live['davies_bouldin']:+.4f} vs K-Means",
            delta_color="inverse",
        )
        m3.metric(
            "Calinski-Harabasz Score",
            f"{metrics_live['calinski_harabasz']:,.1f}",
        )
        m4.metric(
            "Proporsi Klaster Terbesar",
            f"{metrics_live['max_cluster_pct']:.1f}%",
            delta="Efek Chaining!" if metrics_live["max_cluster_pct"] > 85 else "Seimbang",
            delta_color="inverse" if metrics_live["max_cluster_pct"] > 85 else "normal",
        )

        col_dendro, col_pca = st.columns(2)

        with col_dendro:
            scipy_metric = "cityblock" if live_metric == "manhattan" else live_metric
            # Batasi dendrogram live maksimal 2500 titik agar interaktif responsif (<1 detik)
            X_dendro = X_live[: min(len(X_live), 2500)]
            cond_d = pdist(X_dendro, metric=scipy_metric)
            Z_live = scipy_linkage(cond_d, method=live_linkage)
            cpcc_val, _ = cophenet(Z_live, cond_d)

            h_up = float(Z_live[-(live_k - 1), 2])
            h_lo = float(Z_live[-live_k, 2])
            cut_h = 0.5 * (h_up + h_lo)

            fig_d, ax_d = plt.subplots(figsize=(7.5, 5.2))
            dendrogram(
                Z_live,
                truncate_mode="lastp",
                p=truncate_p,
                color_threshold=cut_h,
                above_threshold_color="#636e72",
                leaf_rotation=90.0,
                leaf_font_size=8.0,
                show_contracted=True,
                ax=ax_d,
            )
            ax_d.axhline(
                cut_h,
                color="#d63031",
                linestyle="--",
                linewidth=1.8,
                label=f"Potong k={live_k} (h={cut_h:.2f})",
            )
            ax_d.set_title(
                f"Truncated Dendrogram ({live_linkage.capitalize()}) | CPCC = {cpcc_val:.4f}",
                fontweight="bold",
            )
            ax_d.set_xlabel(f"{truncate_p} Cabang Teratas")
            ax_d.set_ylabel("Jarak Penggabungan")
            ax_d.legend(loc="upper right")
            fig_d.tight_layout()
            st.pyplot(fig_d)
            plt.close(fig_d)

        with col_pca:
            pca_live = PCA(n_components=2, random_state=RANDOM_STATE)
            coords_live = pca_live.fit_transform(X_live)
            evr = pca_live.explained_variance_ratio_ * 100.0

            fig_p, ax_p = plt.subplots(figsize=(7.5, 5.2))
            palette = sns.color_palette("tab10", live_k)
            for c_idx in range(live_k):
                mask = labels_live == c_idx
                ax_p.scatter(
                    coords_live[mask, 0],
                    coords_live[mask, 1],
                    s=16,
                    alpha=0.65,
                    color=palette[c_idx],
                    label=f"C{c_idx} (n={int(mask.sum())})",
                )
            ax_p.set_title(
                f"Sebaran {live_k} Klaster di Ruang PCA 2D", fontweight="bold"
            )
            ax_p.set_xlabel(f"PC1 ({evr[0]:.1f}% Varians)")
            ax_p.set_ylabel(f"PC2 ({evr[1]:.1f}% Varians)")
            ax_p.legend(loc="best", fontsize=8)
            fig_p.tight_layout()
            st.pyplot(fig_p)
            plt.close(fig_p)

        with st.expander("Verifikasi Algoritma Inti AHC From Scratch (NumPy) vs Scikit-Learn"):
            st.write(
                "Pengujian kesamaan partisi klaster antara kelas `ScratchAgglomerativeClustering` "
                "(dibangun dari nol dengan rumus rekurensi Lance-Williams & centroid Ward) terhadap `scikit-learn`:"
            )
            scratch_check_df = verify_scratch_vs_library(
                split.X_train_scaled, sample_size=200, n_clusters=live_k
            )
            st.dataframe(scratch_check_df, use_container_width=True)

    # TAB 2: EDA
    with tabs[1]:
        st.subheader("Exploratory Data Analysis (EDA) — 16 Fitur Morfologi")
        st.write("Contoh 10 baris pertama data morfologi kacang kering (tanpa label saat klastering):")
        st.dataframe(split.X_train_raw.head(10), use_container_width=True)

        desc_path = TABLES_DIR / "01_eda_descriptive_statistics.csv"
        if desc_path.exists():
            st.markdown("**Statistik Deskriptif, Skewness, & Jumlah Pencilan (IQR):**")
            st.dataframe(pd.read_csv(desc_path, index_col=0), use_container_width=True)

        col_f1, col_f2 = st.columns(2)
        if (FIGURES_DIR / "01_eda_distributions_outliers.png").exists():
            col_f1.image(
                str(FIGURES_DIR / "01_eda_distributions_outliers.png"),
                caption="Distribusi Z-Score & Ketimpangan Skala Fitur",
            )
        if (FIGURES_DIR / "02_eda_correlation_heatmap.png").exists():
            col_f2.image(
                str(FIGURES_DIR / "02_eda_correlation_heatmap.png"),
                caption="Matriks Korelasi Pearson 16 Fitur Morfologi",
            )

    # TAB 3: TUNING & BASELINE
    with tabs[2]:
        st.subheader("Perbandingan Metode Linkage, Tuning Hiperparameter & Baseline K-Means")
        if (FIGURES_DIR / "04_dendrogram_comparison_4linkages.png").exists():
            st.image(
                str(FIGURES_DIR / "04_dendrogram_comparison_4linkages.png"),
                caption="Perbandingan Dendrogram Empat Metode Linkage pada Data Latih Penuh",
            )
        if (FIGURES_DIR / "05_linkage_metrics_across_k.png").exists():
            st.image(
                str(FIGURES_DIR / "05_linkage_metrics_across_k.png"),
                caption="Kurva Metrik Internal Keempat Linkage vs Baseline K-Means",
            )
        if (FIGURES_DIR / "06_tuning_heatmap_linkage_metric.png").exists():
            st.image(
                str(FIGURES_DIR / "06_tuning_heatmap_linkage_metric.png"),
                caption="Heatmap Ruang Pencarian Hiperparameter (Linkage x Metrik Jarak x k)",
            )

        k7_path = TABLES_DIR / "08_head_to_head_k7_comparison.csv"
        if k7_path.exists():
            st.markdown("**Tabel Perbandingan Head-to-Head pada k = 7:**")
            st.dataframe(pd.read_csv(k7_path), use_container_width=True)

    # TAB 4: PROFIL KLASTER & SIMULATOR BIJI BARU
    with tabs[3]:
        st.subheader("Interpretasi Profil Morfologi Klaster & Simulator Biji Kacang")
        if (FIGURES_DIR / "08_cluster_morphology_profiles.png").exists():
            st.image(
                str(FIGURES_DIR / "08_cluster_morphology_profiles.png"),
                caption="Profil Rata-rata Z-Score Klaster & Daya Pembeda Fitur (ANOVA Eta-Squared)",
            )

        prof_path = TABLES_DIR / "10_cluster_profiles_raw_units.csv"
        if prof_path.exists():
            st.markdown("**Tabel Rata-rata Fitur Morfologi per Klaster (Satuan Asli):**")
            st.dataframe(pd.read_csv(prof_path), use_container_width=True)

        bundle_path = MODELS_DIR / "ahc_drybean_bundle.joblib"
        if bundle_path.exists():
            st.divider()
            st.markdown("### Simulator Pemetaan Biji Kacang ke Klaster Morfologi Terdekat")
            bundle = joblib.load(bundle_path)
            sample_idx = st.number_input(
                "Pilih indeks sampel dari Data Validasi (0 s.d. "
                f"{len(split.X_val_raw) - 1}) sebagai nilai awal:",
                min_value=0,
                max_value=len(split.X_val_raw) - 1,
                value=15,
                step=1,
            )
            base_row = split.X_val_raw.iloc[int(sample_idx)].copy()

            s1, s2, s3, s4 = st.columns(4)
            area_val = s1.slider(
                "Area (px²)",
                float(df_clean["Area"].min()),
                float(df_clean["Area"].max()),
                float(base_row["Area"]),
            )
            major_val = s2.slider(
                "MajorAxisLength (px)",
                float(df_clean["MajorAxisLength"].min()),
                float(df_clean["MajorAxisLength"].max()),
                float(base_row["MajorAxisLength"]),
            )
            minor_val = s3.slider(
                "MinorAxisLength (px)",
                float(df_clean["MinorAxisLength"].min()),
                float(df_clean["MinorAxisLength"].max()),
                float(base_row["MinorAxisLength"]),
            )
            round_val = s4.slider(
                "Roundness",
                float(df_clean["Roundness"].min()),
                float(df_clean["Roundness"].max()),
                float(base_row["Roundness"]),
            )

            sim_row = base_row.copy()
            sim_row["Area"] = area_val
            sim_row["ConvexArea"] = area_val * 1.012
            sim_row["EquivDiameter"] = float(np.sqrt(4.0 * area_val / np.pi))
            sim_row["MajorAxisLength"] = major_val
            sim_row["MinorAxisLength"] = minor_val
            sim_row["AspectRatio"] = major_val / max(minor_val, 1e-6)
            sim_row["Roundness"] = round_val
            sim_row["Compactness"] = sim_row["EquivDiameter"] / max(major_val, 1e-6)
            sim_row["ShapeFactor1"] = major_val / max(area_val, 1.0)
            sim_row["ShapeFactor2"] = minor_val / max(area_val, 1.0)
            sim_row["ShapeFactor3"] = sim_row["Compactness"] ** 2

            x_vec_scaled = bundle["scaler"].transform(
                sim_row[bundle["feature_names"]].to_numpy(dtype=np.float64).reshape(1, -1)
            )
            nearest_cluster = int(
                pairwise_distances_argmin(
                    x_vec_scaled, bundle["cluster_centroids_scaled"]
                )[0]
            )
            prof_df = bundle["cluster_profiles_raw"]
            maj_df = bundle["cluster_majority_df"]
            morph_label = prof_df.loc[
                prof_df["Cluster"] == nearest_cluster, "Morphology_Profile"
            ].iloc[0]
            dom_var = maj_df.loc[
                maj_df["Cluster"] == nearest_cluster, "Dominant_Variety"
            ].iloc[0]

            st.success(
                f"Biji kacang tersebut dipetakan ke **Klaster {nearest_cluster}** "
                f"(*{morph_label}*) — Karakteristik ini paling bersesuaian dengan varietas **{dom_var}**."
            )

    # TAB 5: STABILITAS & POST-HOC
    with tabs[4]:
        st.subheader("Uji Stabilitas Data Validasi & Evaluasi Eksternal Post-Hoc")
        stab_path = TABLES_DIR / "09_validation_stability_results.csv"
        if stab_path.exists():
            st.markdown("**Konsistensi Struktur Klaster pada Data Validasi (Bebas Data Leakage):**")
            st.dataframe(pd.read_csv(stab_path), use_container_width=True)

        if summary is not None and "posthoc_ward_k7" in summary:
            ph = summary["posthoc_ward_k7"]
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Adjusted Rand Index (ARI)", f"{ph['ARI']:.4f}")
            p2.metric("Normalized Mutual Info (NMI)", f"{ph['NMI']:.4f}")
            p3.metric("V-Measure", f"{ph['v_measure']:.4f}")
            p4.metric("Cluster Purity", f"{ph['purity'] * 100:.2f}%")

        if (FIGURES_DIR / "09_posthoc_variety_contingency.png").exists():
            st.image(
                str(FIGURES_DIR / "09_posthoc_variety_contingency.png"),
                caption="Matriks Kontingensi Post-Hoc terhadap 7 Varietas Terdaftar",
            )


if __name__ == "__main__":
    main()
