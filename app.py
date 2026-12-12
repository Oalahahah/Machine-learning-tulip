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
from src.visualization import safe_dendrogram_recursion

st.set_page_config(
    page_title="AHC Dry Bean Clustering — Metode 11",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Memuat dan menyiapkan Dry Bean Dataset...")
def get_cached_dataset(scaler_name: str = "robust"):
    df_raw = load_dry_bean_dataset(prefer_arff=True)
    df_clean, n_dup = deduplicate_dataset(df_raw)
    X_clean, y_ref = split_features_and_reference(df_clean)
    split = prepare_train_validation_split(
        X_clean,
        y_ref,
        test_size=0.20,
        scaler_name=scaler_name,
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


def compute_physically_consistent_bean_features(
    area: float,
    major_axis: float,
    minor_axis: float,
    roundness: float,
    solidity: float,
    extent: float,
) -> pd.Series:
    """
    Menghitung seluruh 16 fitur morfologi secara konsisten berdasarkan persamaan
    geometri analitik Koklu & Ozkan (2020) tanpa konstanta tebakan:
      - Perimeter      : R = 4*pi*A / P^2  => P = sqrt(4*pi*A / R)
      - ConvexArea     : S = A / C         => C = A / S
      - EquivDiameter  : Ed = sqrt(4*A / pi)
      - AspectRatio    : K = L / l
      - Eccentricity   : Ec = sqrt(max(0, 1 - (l / L)^2))
      - Compactness    : CO = Ed / L
      - ShapeFactor1   : SF1 = L / A
      - ShapeFactor2   : SF2 = l / A
      - ShapeFactor3   : SF3 = 4*A / (pi * L^2) = CO^2
      - ShapeFactor4   : SF4 = A / ((pi / 4) * L * l)
    """
    L = max(major_axis, 1e-6)
    l_eff = min(max(minor_axis, 1e-6), L)
    A = max(area, 1.0)
    R = np.clip(roundness, 1e-4, 1.0)
    S = np.clip(solidity, 1e-4, 1.0)
    Ex = np.clip(extent, 1e-4, 1.0)

    perimeter = float(np.sqrt((4.0 * np.pi * A) / R))
    convex_area = float(A / S)
    equiv_diam = float(np.sqrt((4.0 * A) / np.pi))
    aspect_ratio = float(L / l_eff)
    eccentricity = float(np.sqrt(max(0.0, 1.0 - (l_eff / L) ** 2)))
    compactness = float(equiv_diam / L)
    sf1 = float(L / A)
    sf2 = float(l_eff / A)
    sf3 = float(compactness**2)
    sf4 = float(np.clip(A / ((np.pi / 4.0) * L * l_eff), 0.0, 1.0))

    return pd.Series(
        {
            "Area": A,
            "Perimeter": perimeter,
            "MajorAxisLength": L,
            "MinorAxisLength": l_eff,
            "AspectRatio": aspect_ratio,
            "Eccentricity": eccentricity,
            "ConvexArea": convex_area,
            "EquivDiameter": equiv_diam,
            "Extent": Ex,
            "Solidity": S,
            "Roundness": R,
            "Compactness": compactness,
            "ShapeFactor1": sf1,
            "ShapeFactor2": sf2,
            "ShapeFactor3": sf3,
            "ShapeFactor4": sf4,
        }
    )[FEATURE_COLUMNS]


def main() -> None:
    st.title(
        "Pengelompokan Varietas Kacang Kering Berdasarkan Fitur Morfologi "
        "Menggunakan Agglomerative Hierarchical Clustering"
    )

    summary = load_saved_summary()
    active_scaler = (
        summary["dataset"]["selected_scaler"]
        if summary is not None and "dataset" in summary
        else "robust"
    )
    default_tuned_k = (
        int(summary["selected_final_model"]["n_clusters"])
        if summary is not None and "selected_final_model" in summary
        else 5
    )

    st.caption(
        "Tugas PjBL Machine Learning — Metode 11 (Hierarchical Clustering) | "
        "Perbandingan Metode Linkage (Ward, Complete, Average, Single) vs Baseline K-Means | "
        f"Scaler Terpilih: {active_scaler.capitalize()}Scaler | Reproducible (RANDOM_STATE = {RANDOM_STATE})"
    )

    df_raw, df_clean, n_dup, split = get_cached_dataset(scaler_name=active_scaler)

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
            "Catatan Teori: Metode **Ward** meminimalkan kenaikan varians intra-klaster (Delta-SSE), "
            "sehingga secara matematis hanya valid pada jarak **Euclidean**."
        )
    else:
        live_metric = st.sidebar.selectbox(
            "Pilih Metrik Jarak:",
            options=["euclidean", "manhattan", "cosine"],
            index=0,
        )

    live_k = st.sidebar.slider(
        "Jumlah Klaster (n_clusters = k):",
        min_value=2,
        max_value=10,
        value=default_tuned_k,
        step=1,
    )
    live_sample_n = st.sidebar.select_slider(
        "Ukuran Sampel Simulasi Live:",
        options=[500, 1000, 2000, 4000, len(split.X_train_scaled)],
        value=1000,
    )
    truncate_p = st.sidebar.slider(
        "Jumlah Cabang Dendrogram (lastp):", min_value=12, max_value=50, value=25
    )

    tabs = st.tabs(
        [
            "1. Eksperimen Live & Dendrogram",
            "2. EDA & Pra-pemrosesan",
            "3. Elbow WSS, Tuning & Baseline",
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
                rng.choice(
                    len(split.X_train_scaled), size=live_sample_n, replace=False
                )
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
            "WSS / Inertia (SSE)",
            f"{metrics_live['wss_inertia']:,.1f}",
        )
        m4.metric(
            "Entropi Keseimbangan (H_norm)",
            f"{metrics_live['normalized_entropy']:.3f}",
            delta=(
                "Chaining Degeneratif!"
                if metrics_live["is_degenerate_chaining"]
                else f"Terbesar: {metrics_live['max_cluster_pct']:.1f}%"
            ),
            delta_color=(
                "inverse" if metrics_live["is_degenerate_chaining"] else "normal"
            ),
        )

        col_dendro, col_pca = st.columns(2)

        with col_dendro:
            scipy_metric = "cityblock" if live_metric == "manhattan" else live_metric
            X_dendro = X_live[: min(len(X_live), 2500)]
            cond_d = np.clip(pdist(X_dendro, metric=scipy_metric), 0.0, None)
            Z_live = scipy_linkage(cond_d, method=live_linkage)
            cpcc_val, _ = cophenet(Z_live, cond_d)

            h_up = float(Z_live[-(live_k - 1), 2])
            h_lo = float(Z_live[-live_k, 2])
            cut_h = 0.5 * (h_up + h_lo)

            fig_d, ax_d = plt.subplots(figsize=(7.5, 5.2))
            with safe_dendrogram_recursion(len(Z_live)):
                dendrogram(
                    Z_live,
                    truncate_mode="lastp",
                    p=truncate_p,
                    color_threshold=cut_h,
                    above_threshold_color="#636e72",
                    leaf_rotation=90.0,
                    leaf_font_size=8.0,
                    show_contracted=False,
                    ax=ax_d,
                )
            ax_d.axhline(
                cut_h,
                color="#d63031",
                linestyle="--",
                linewidth=1.8,
                label=f"Potong k={live_k} (h={cut_h:.2f})",
            )
            cpcc_label = (
                f"CPCC = {cpcc_val:.4f} (*skala Delta-SSE)"
                if live_linkage == "ward"
                else f"CPCC = {cpcc_val:.4f}"
            )
            ax_d.set_title(
                f"Truncated Dendrogram ({live_linkage.capitalize()}) | {cpcc_label}",
                fontweight="bold",
            )
            ax_d.set_xlabel(f"{truncate_p} Cabang Teratas")
            ax_d.set_ylabel(
                "Akar Delta-SSE" if live_linkage == "ward" else "Jarak Penggabungan"
            )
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

        with st.expander(
            "Verifikasi Algoritma Inti AHC From Scratch (NumPy) vs Scikit-Learn"
        ):
            st.write(
                "Pengujian kesamaan partisi klaster antara kelas `ScratchAgglomerativeClustering` "
                "(dibangun dari nol dengan rumus rekurensi Lance-Williams & centroid Ward) terhadap `scikit-learn`:"
            )
            scratch_check_df = verify_scratch_vs_library(
                split.X_train_scaled, sample_size=200, n_clusters=live_k
            )
            st.dataframe(scratch_check_df, width="stretch")

    # TAB 2: EDA & PRA-PEMROSESAN
    with tabs[1]:
        st.subheader("Exploratory Data Analysis (EDA) & Justifikasi Pemilihan Scaler")
        st.write(
            "Contoh 10 baris pertama data morfologi kacang kering (kolom `Class` dibuang sebelum klastering):"
        )
        st.dataframe(split.X_train_raw.head(10), width="stretch")

        prep_path = TABLES_DIR / "03_preprocessing_scheme_comparison.csv"
        if prep_path.exists():
            st.markdown(
                "**Perbandingan Objektif Skema Pra-pemrosesan (`RobustScaler` vs `StandardScaler`):**"
            )
            st.dataframe(pd.read_csv(prep_path), width="stretch")

        desc_path = TABLES_DIR / "01_eda_descriptive_statistics.csv"
        if desc_path.exists():
            st.markdown("**Statistik Deskriptif, Skewness, & Jumlah Pencilan (IQR):**")
            st.dataframe(pd.read_csv(desc_path, index_col=0), width="stretch")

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

    # TAB 3: ELBOW WSS, TUNING & BASELINE
    with tabs[2]:
        st.subheader(
            "Kurva Elbow WSS/Inertia, Perbandingan Metode Linkage & Tuning Hiperparameter"
        )
        if (FIGURES_DIR / "05a_elbow_wss_curve.png").exists():
            st.image(
                str(FIGURES_DIR / "05a_elbow_wss_curve.png"),
                caption="Evaluasi Metode Elbow (Within-Cluster Sum of Squares / Inertia)",
            )
        if (FIGURES_DIR / "04_dendrogram_comparison_4linkages.png").exists():
            st.image(
                str(FIGURES_DIR / "04_dendrogram_comparison_4linkages.png"),
                caption="Perbandingan Dendrogram Empat Metode Linkage pada Data Latih Penuh",
            )
        if (FIGURES_DIR / "05_linkage_metrics_across_k.png").exists():
            st.image(
                str(FIGURES_DIR / "05_linkage_metrics_across_k.png"),
                caption="Kurva Metrik Internal & Entropi Keseimbangan Keempat Linkage vs Baseline K-Means",
            )
        if (FIGURES_DIR / "06_tuning_heatmap_linkage_metric.png").exists():
            st.image(
                str(FIGURES_DIR / "06_tuning_heatmap_linkage_metric.png"),
                caption="Heatmap Ruang Pencarian Hiperparameter (Linkage x Metrik Jarak x k)",
            )

        tuned_h2h_path = TABLES_DIR / "08_head_to_head_tuned_model_comparison.csv"
        if tuned_h2h_path.exists():
            st.markdown(
                f"**Perbandingan Head-to-Head pada Jumlah Klaster Hasil Tuning (k = {default_tuned_k}):**"
            )
            st.dataframe(pd.read_csv(tuned_h2h_path), width="stretch")

        dom_k7_path = TABLES_DIR / "08b_domain_reference_k7_comparison.csv"
        if dom_k7_path.exists():
            st.markdown(
                "**Benchmark Referensi Domain 7 Varietas Terdaftar (k = 7, Evaluasi Pembanding Post-Hoc):**"
            )
            st.dataframe(pd.read_csv(dom_k7_path), width="stretch")

    # TAB 4: PROFIL KLASTER & SIMULATOR BIJI BARU
    with tabs[3]:
        st.subheader("Interpretasi Profil Morfologi Klaster & Simulator Fisik Biji Kacang")
        if (FIGURES_DIR / "07_silhouette_analysis_best_ahc.png").exists():
            st.image(
                str(FIGURES_DIR / "07_silhouette_analysis_best_ahc.png"),
                caption="Analisis Pisau Silhouette & Sebaran PCA 2D Model Utama Hasil Tuning",
            )
        if (FIGURES_DIR / "08_cluster_morphology_profiles.png").exists():
            st.image(
                str(FIGURES_DIR / "08_cluster_morphology_profiles.png"),
                caption="Profil Rata-rata Z-Score Klaster & Daya Pembeda Fitur (ANOVA Eta-Squared)",
            )

        prof_path = TABLES_DIR / "10_cluster_profiles_raw_units.csv"
        if prof_path.exists():
            st.markdown("**Tabel Rata-rata Fitur Morfologi per Klaster (Satuan Asli):**")
            st.dataframe(pd.read_csv(prof_path), width="stretch")

        bundle_path = MODELS_DIR / "ahc_drybean_bundle.joblib"
        if bundle_path.exists():
            st.divider()
            st.markdown(
                "### Simulator Pemetaan Biji Kacang Baru (Konsisten Secara Geometri Fisik)"
            )
            bundle = joblib.load(bundle_path)
            sample_idx = st.number_input(
                "Pilih indeks sampel acuan dari Data Validasi (0 s.d. "
                f"{len(split.X_val_raw) - 1}):",
                min_value=0,
                max_value=len(split.X_val_raw) - 1,
                value=15,
                step=1,
            )
            base_row = split.X_val_raw.iloc[int(sample_idx)]

            s1, s2, s3 = st.columns(3)
            area_val = s1.slider(
                "Area A (px²)",
                float(df_clean["Area"].min()),
                float(df_clean["Area"].max()),
                float(base_row["Area"]),
            )
            major_val = s2.slider(
                "MajorAxisLength L (px)",
                float(df_clean["MajorAxisLength"].min()),
                float(df_clean["MajorAxisLength"].max()),
                float(base_row["MajorAxisLength"]),
            )
            max_minor_allowed = min(float(df_clean["MinorAxisLength"].max()), major_val)
            default_minor = min(float(base_row["MinorAxisLength"]), max_minor_allowed)
            minor_val = s3.slider(
                "MinorAxisLength l <= L (px)",
                float(df_clean["MinorAxisLength"].min()),
                max(max_minor_allowed, float(df_clean["MinorAxisLength"].min()) + 1.0),
                default_minor,
            )

            s4, s5, s6 = st.columns(3)
            round_val = s4.slider(
                "Roundness R = 4*pi*A / P²",
                float(df_clean["Roundness"].min()),
                float(df_clean["Roundness"].max()),
                float(base_row["Roundness"]),
            )
            solidity_val = s5.slider(
                "Solidity S = A / ConvexArea",
                float(df_clean["Solidity"].min()),
                float(df_clean["Solidity"].max()),
                float(base_row["Solidity"]),
            )
            extent_val = s6.slider(
                "Extent Ex",
                float(df_clean["Extent"].min()),
                float(df_clean["Extent"].max()),
                float(base_row["Extent"]),
            )

            sim_row = compute_physically_consistent_bean_features(
                area=area_val,
                major_axis=major_val,
                minor_axis=minor_val,
                roundness=round_val,
                solidity=solidity_val,
                extent=extent_val,
            )

            x_vec_scaled = bundle["scaler"].transform(
                sim_row[bundle["feature_names"]]
                .to_numpy(dtype=np.float64)
                .reshape(1, -1)
            )
            nearest_cluster = int(
                pairwise_distances_argmin(
                    x_vec_scaled,
                    bundle["cluster_centroids_scaled"],
                    metric=bundle["final_metric"],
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
                f"Model Terpilih (**{bundle['final_linkage'].capitalize()} Linkage, k={bundle['final_k']}**) "
                f"memetakan biji ini ke **Klaster {nearest_cluster}** (*{morph_label}*) — "
                f"Pada analisis post-hoc, klaster ini didominasi oleh varietas **{dom_var}**."
            )
            with st.expander("Lihat Vektor 16 Fitur Morfologi Hasil Perhitungan Analitik"):
                st.dataframe(sim_row.to_frame(name="Nilai Fitur").T, width="stretch")

    # TAB 5: STABILITAS & POST-HOC
    with tabs[4]:
        st.subheader(
            "Uji Stabilitas Simetris (AHC vs K-Means) & Evaluasi Eksternal Post-Hoc"
        )
        stab_path = TABLES_DIR / "09_validation_stability_results.csv"
        if stab_path.exists():
            st.markdown(
                "**Konsistensi Struktur Klaster pada Data Validasi 20% (AHC Terpilih vs Baseline K-Means):**"
            )
            st.dataframe(pd.read_csv(stab_path), width="stretch")

        ph_sum_path = TABLES_DIR / "13_posthoc_train_vs_val_summary.csv"
        if ph_sum_path.exists():
            st.markdown(
                "**Perbandingan Evaluasi Eksternal Post-Hoc pada Data Latih (80%) DAN Data Validasi (20%):**"
            )
            st.dataframe(pd.read_csv(ph_sum_path), width="stretch")

        if (FIGURES_DIR / "09_posthoc_variety_contingency.png").exists():
            st.image(
                str(FIGURES_DIR / "09_posthoc_variety_contingency.png"),
                caption="Matriks Kontingensi Post-Hoc terhadap 7 Varietas Terdaftar",
            )


if __name__ == "__main__":
    main()
