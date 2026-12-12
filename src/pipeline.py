"""
Skrip orkestrasi utama (End-to-End Reproducible Pipeline) untuk menjalankan seluruh
tahapan proyek dari awal sampai akhir dengan hasil deterministik (RANDOM_STATE = 42).

Dapat dijalankan langsung dari terminal:
    python -m src.pipeline
"""

from __future__ import annotations

import json
import matplotlib

matplotlib.use("Agg")

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA

from .config import (
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    ensure_output_dirs,
)
from .data_loader import (
    inspect_data_quality,
    load_dry_bean_dataset,
    split_features_and_reference,
)
from .evaluation import (
    build_cluster_profiles,
    compute_feature_importance_anova,
    evaluate_external_posthoc,
)
from .modeling import (
    compute_cluster_internal_metrics,
    compute_scipy_hierarchies_and_cpcc,
    evaluate_validation_stability,
    run_ahc_hyperparameter_search,
    run_kmeans_baseline,
    select_best_ahc_configuration,
)
from .preprocessing import deduplicate_dataset, prepare_train_validation_split
from .scratch_ahc import verify_scratch_vs_library
from .visualization import (
    plot_cluster_morphology_profiles,
    plot_correlation_heatmap,
    plot_dendrogram_comparison,
    plot_eda_distributions_and_outliers,
    plot_linkage_and_baseline_metrics,
    plot_posthoc_variety_comparison,
    plot_silhouette_and_pca_clusters,
    plot_tuning_heatmap,
    plot_unlabeled_pca_exploration,
)


def run_full_pipeline() -> dict[str, object]:
    """Menjalankan seluruh alur proyek secara berurutan dan menyimpan semua artefak."""
    ensure_output_dirs()
    print("=" * 78)
    print("PJBL MACHINE LEARNING - METODE 11: AGGLOMERATIVE HIERARCHICAL CLUSTERING")
    print("=" * 78)

    # 1. PEMUATAN DATA & INSPEKSI AWAL (EDA)
    print("\n[1/7] Memuat Dry Bean Dataset & menjalankan pemeriksaan kualitas data...")
    df_raw = load_dry_bean_dataset(prefer_arff=True)
    quality_info = inspect_data_quality(df_raw)
    print(
        f"      Jumlah baris awal : {quality_info['n_rows']} | "
        f"Fitur morfologi : {quality_info['n_features']} | "
        f"Missing values : {quality_info['missing_total']} | "
        f"Baris duplikat fitur : {quality_info['duplicate_feature_rows']}"
    )

    quality_info["descriptive_stats"].to_csv(
        TABLES_DIR / "01_eda_descriptive_statistics.csv"
    )
    quality_info["high_correlation_pairs"].to_csv(
        TABLES_DIR / "02_eda_high_correlation_pairs.csv", index=False
    )

    X_raw_all, _ = split_features_and_reference(df_raw)
    plot_eda_distributions_and_outliers(X_raw_all)
    plot_correlation_heatmap(quality_info["correlation_matrix"])

    # 2. PRA-PEMROSESAN & PEMBAGIAN DATA BEBAS KEBOCORAN (ANTI-DATA LEAKAGE)
    print("\n[2/7] Membersihkan duplikat & membagi data Train/Validasi (80:20) tanpa data leakage...")
    df_clean, n_removed = deduplicate_dataset(df_raw)
    X_clean, y_ref_clean = split_features_and_reference(df_clean)
    print(f"      Duplikat dihapus  : {n_removed} baris -> Sisa data bersih: {len(df_clean)} baris")

    # Bandingkan 4 skema pra-pemrosesan secara objektif pada Ward Linkage (k=7 referensi domain)
    prep_comparison_rows: list[dict[str, object]] = []
    splits_cache: dict[str, object] = {}
    for scaler_opt in ("standard", "robust"):
        for non_red in (False, True):
            key = f"{scaler_opt}_{'10fitur_nonredundan' if non_red else '16fitur_lengkap'}"
            sp = prepare_train_validation_split(
                X_clean,
                y_ref_clean,
                test_size=0.20,
                scaler_name=scaler_opt,
                use_non_redundant_features=non_red,
                random_state=RANDOM_STATE,
            )
            splits_cache[key] = sp
            probe_labels = AgglomerativeClustering(
                n_clusters=7, linkage="ward", metric="euclidean"
            ).fit_predict(sp.X_train_scaled)
            m = compute_cluster_internal_metrics(sp.X_train_scaled, probe_labels)
            prep_comparison_rows.append(
                {
                    "scheme_key": key,
                    "scaler": scaler_opt,
                    "feature_set": "10 Fitur Non-Redundan" if non_red else "16 Fitur Lengkap",
                    "n_features": len(sp.feature_names),
                    "probe_ward_k7_silhouette": m["silhouette"],
                    "probe_ward_k7_davies_bouldin": m["davies_bouldin"],
                    "probe_ward_k7_calinski_harabasz": m["calinski_harabasz"],
                }
            )

    prep_comp_df = pd.DataFrame(prep_comparison_rows)
    prep_comp_df.to_csv(TABLES_DIR / "03_preprocessing_scheme_comparison.csv", index=False)

    # Gunakan skema utama 16 Fitur Lengkap + StandardScaler agar seluruh fitur morfologi pada judul
    # terwakili secara utuh, sembari mencatat hasil komparasi RobustScaler & subset non-redundan.
    primary_split = splits_cache["standard_16fitur_lengkap"]
    plot_unlabeled_pca_exploration(primary_split.X_train_scaled)

    # 3. VERIFIKASI ALGORITMA INTI DARI NOL (FROM SCRATCH) - POIN NILAI TAMBAH
    print("\n[3/7] Memverifikasi implementasi AHC From Scratch (NumPy) terhadap scikit-learn...")
    scratch_df = verify_scratch_vs_library(
        primary_split.X_train_scaled,
        sample_size=250,
        n_clusters=7,
        random_state=RANDOM_STATE,
    )
    scratch_df.to_csv(TABLES_DIR / "04_scratch_vs_sklearn_verification.csv", index=False)
    print(scratch_df.to_string(index=False))

    # 4. ANALISIS STRUKTUR HIERARKI SCIPY, DENDROGRAM & COPHENETIC CORRELATION
    print("\n[4/7] Menghitung matriks hierarki SciPy, Cophenetic Correlation (CPCC), & Dendrogram...")
    linkage_matrices, cpcc_df = compute_scipy_hierarchies_and_cpcc(
        primary_split.X_train_scaled, metric="euclidean"
    )
    cpcc_df.to_csv(TABLES_DIR / "05_cophenetic_correlation_comparison.csv", index=False)
    print(cpcc_df.to_string(index=False))

    # 5. HYPERPARAMETER TUNING AHC & BASELINE K-MEANS
    print("\n[5/7] Menjalankan Grid Search AHC (linkage x metric x k=2..10) & Baseline K-Means...")
    ahc_tuning_df = run_ahc_hyperparameter_search(primary_split.X_train_scaled)
    ahc_tuning_df.to_csv(TABLES_DIR / "06_ahc_hyperparameter_grid_results.csv", index=False)

    kmeans_df = run_kmeans_baseline(
        primary_split.X_train_scaled, random_state=RANDOM_STATE
    )
    kmeans_df.to_csv(TABLES_DIR / "07_kmeans_baseline_results.csv", index=False)

    best_selection = select_best_ahc_configuration(ahc_tuning_df, min_clusters_domain=5)
    granular_best = best_selection["granular_best"]
    global_best = best_selection["global_best"]

    # Selain konfigurasi granular optimal berdasarkan skor komposit internal, evaluasi juga k=7
    # (sesuai jumlah kelompok varietas di domain) pada keempat metode linkage untuk perbandingan apel-ke-apel.
    chosen_linkage = str(granular_best["linkage"])
    chosen_metric = str(granular_best["metric"])
    chosen_k = int(granular_best["n_clusters"])

    print(
        f"      Konfigurasi Global Non-Degeneratif Terbaik : "
        f"{global_best['linkage']} + {global_best['metric']} (k={global_best['n_clusters']}, "
        f"Silhouette={global_best['silhouette']:.4f})"
    )
    print(
        f"      Konfigurasi Varietal Granular Terpilih     : "
        f"{chosen_linkage} + {chosen_metric} (k={chosen_k}, "
        f"Silhouette={granular_best['silhouette']:.4f}, DBI={granular_best['davies_bouldin']:.4f})"
    )

    plot_dendrogram_comparison(linkage_matrices, cpcc_df, target_k=7)
    plot_linkage_and_baseline_metrics(ahc_tuning_df, kmeans_df)
    plot_tuning_heatmap(ahc_tuning_df)

    # Perbandingan langsung keempat linkage + K-Means pada k=7 (benchmark varietas kacang)
    k7_rows: list[dict[str, object]] = []
    for method in ("ward", "complete", "average", "single"):
        lbl = AgglomerativeClustering(
            n_clusters=7, linkage=method, metric="euclidean"
        ).fit_predict(primary_split.X_train_scaled)
        int_m = compute_cluster_internal_metrics(primary_split.X_train_scaled, lbl)
        ext_m = evaluate_external_posthoc(primary_split.y_train_ref, lbl)
        k7_rows.append(
            {
                "method": f"AHC ({method.capitalize()})",
                "n_clusters": 7,
                **int_m,
                "posthoc_ARI": ext_m["adjusted_rand_index"],
                "posthoc_NMI": ext_m["normalized_mutual_info"],
                "posthoc_purity": ext_m["cluster_purity"],
            }
        )
    km7_lbl = KMeans(n_clusters=7, n_init=10, random_state=RANDOM_STATE).fit_predict(
        primary_split.X_train_scaled
    )
    km7_int = compute_cluster_internal_metrics(primary_split.X_train_scaled, km7_lbl)
    km7_ext = evaluate_external_posthoc(primary_split.y_train_ref, km7_lbl)
    k7_rows.append(
        {
            "method": "K-Means (Baseline)",
            "n_clusters": 7,
            **km7_int,
            "posthoc_ARI": km7_ext["adjusted_rand_index"],
            "posthoc_NMI": km7_ext["normalized_mutual_info"],
            "posthoc_purity": km7_ext["cluster_purity"],
        }
    )
    k7_comp_df = pd.DataFrame(k7_rows)
    k7_comp_df.to_csv(TABLES_DIR / "08_head_to_head_k7_comparison.csv", index=False)
    print("\n      Perbandingan Head-to-Head pada k=7:")
    print(k7_comp_df.to_string(index=False))

    # 6. EVALUASI MENDALAM, STABILITAS VALIDASI, PROFIL MORFOLOGI & POST-HOC
    print("\n[6/7] Mengevaluasi stabilitas data validasi, profil morfologi klaster, & analisis post-hoc...")
    # Gunakan Ward Linkage k=7 sebagai model interpretasi varietas utama (serta simpan metrik chosen_k)
    final_linkage = "ward"
    final_metric = "euclidean"
    final_k = 7

    final_ahc = AgglomerativeClustering(
        n_clusters=final_k, linkage=final_linkage, metric=final_metric
    )
    train_labels_final = final_ahc.fit_predict(primary_split.X_train_scaled)

    stability_report = evaluate_validation_stability(
        primary_split.X_train_scaled,
        train_labels_final,
        primary_split.X_val_scaled,
        linkage_name=final_linkage,
        metric_name=final_metric,
        n_clusters=final_k,
    )
    stability_Chosen_report = evaluate_validation_stability(
        primary_split.X_train_scaled,
        AgglomerativeClustering(
            n_clusters=chosen_k, linkage=chosen_linkage, metric=chosen_metric
        ).fit_predict(primary_split.X_train_scaled),
        primary_split.X_val_scaled,
        linkage_name=chosen_linkage,
        metric_name=chosen_metric,
        n_clusters=chosen_k,
    )

    stability_df = pd.DataFrame(
        [
            {
                k: v
                for k, v in stability_report.items()
                if not isinstance(v, np.ndarray)
            },
            {
                k: v
                for k, v in stability_Chosen_report.items()
                if not isinstance(v, np.ndarray)
            },
        ]
    ).drop_duplicates()
    stability_df.to_csv(TABLES_DIR / "09_validation_stability_results.csv", index=False)

    profile_raw_df, profile_z_df = build_cluster_profiles(
        primary_split.X_train_raw,
        primary_split.X_train_scaled,
        train_labels_final,
        primary_split.feature_names,
    )
    profile_raw_df.to_csv(TABLES_DIR / "10_cluster_profiles_raw_units.csv", index=False)
    profile_z_df.reset_index().to_csv(
        TABLES_DIR / "11_cluster_profiles_zscore.csv", index=False
    )

    feat_imp_df = compute_feature_importance_anova(
        primary_split.X_train_scaled,
        train_labels_final,
        primary_split.feature_names,
    )
    feat_imp_df.to_csv(TABLES_DIR / "12_feature_discriminative_anova.csv", index=False)

    posthoc_res = evaluate_external_posthoc(
        primary_split.y_train_ref, train_labels_final
    )
    posthoc_res["contingency_counts"].to_csv(
        TABLES_DIR / "13_posthoc_contingency_counts.csv"
    )
    posthoc_res["contingency_row_pct"].to_csv(
        TABLES_DIR / "14_posthoc_contingency_row_pct.csv"
    )
    posthoc_res["cluster_majority_df"].to_csv(
        TABLES_DIR / "15_posthoc_cluster_dominant_variety.csv", index=False
    )

    plot_silhouette_and_pca_clusters(
        primary_split.X_train_scaled,
        train_labels_final,
        title_suffix=f"Agglomerative Clustering ({final_linkage.capitalize()} Linkage, k={final_k})",
    )
    plot_cluster_morphology_profiles(
        profile_z_df, feat_imp_df, primary_split.feature_names
    )
    plot_posthoc_variety_comparison(
        posthoc_res["contingency_row_pct"],
        primary_split.X_train_scaled,
        primary_split.y_train_ref,
    )

    # 7. PENYIMPANAN ARTEFAK MODEL & RINGKASAN UNTUK DEMO STREAMLIT
    print("\n[7/7] Menyimpan artefak scaler, PCA, centroid klaster, & ringkasan eksperimen...")
    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE).fit(
        primary_split.X_train_scaled
    )
    centroids_scaled = np.vstack(
        [
            primary_split.X_train_scaled[train_labels_final == c].mean(axis=0)
            for c in sorted(np.unique(train_labels_final))
        ]
    )

    artifact_bundle = {
        "random_state": RANDOM_STATE,
        "feature_names": primary_split.feature_names,
        "scaler": primary_split.scaler,
        "pca_2d": pca_2d,
        "final_linkage": final_linkage,
        "final_metric": final_metric,
        "final_k": final_k,
        "cluster_centroids_scaled": centroids_scaled,
        "cluster_profiles_raw": profile_raw_df,
        "cluster_profiles_z": profile_z_df,
        "cluster_majority_df": posthoc_res["cluster_majority_df"],
    }
    joblib.dump(artifact_bundle, MODELS_DIR / "ahc_drybean_bundle.joblib")

    summary_json = {
        "dataset": {
            "raw_rows": quality_info["n_rows"],
            "duplicates_removed": n_removed,
            "clean_rows": int(len(df_clean)),
            "train_rows": int(len(primary_split.X_train_raw)),
            "val_rows": int(len(primary_split.X_val_raw)),
            "n_features": len(primary_split.feature_names),
        },
        "cophenetic_correlation": cpcc_df.to_dict(orient="records"),
        "global_best_internal": global_best,
        "granular_best_internal": granular_best,
        "k7_head_to_head": k7_comp_df.to_dict(orient="records"),
        "validation_stability_ward_k7": {
            k: v
            for k, v in stability_report.items()
            if not isinstance(v, np.ndarray)
        },
        "posthoc_ward_k7": {
            "ARI": posthoc_res["adjusted_rand_index"],
            "NMI": posthoc_res["normalized_mutual_info"],
            "homogeneity": posthoc_res["homogeneity"],
            "completeness": posthoc_res["completeness"],
            "v_measure": posthoc_res["v_measure"],
            "purity": posthoc_res["cluster_purity"],
        },
    }
    with (MODELS_DIR / "experiment_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print("\n" + "=" * 78)
    print("SELESAI! Seluruh grafik, tabel CSV, dan bundel model berhasil disimpan di outputs/.")
    print(f"  - Grafik  : {FIGURES_DIR}")
    print(f"  - Tabel   : {TABLES_DIR}")
    print(f"  - Model   : {MODELS_DIR}")
    print("=" * 78)
    return summary_json


if __name__ == "__main__":
    run_full_pipeline()
