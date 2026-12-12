"""
Skrip orkestrasi utama (End-to-End Reproducible Pipeline) untuk menjalankan seluruh
tahapan proyek dari awal sampai akhir dengan hasil deterministik (RANDOM_STATE = 42).

Cara menjalankan:
  - Eksekusi penuh seluruh dataset (disarankan, teroptimasi ~45-75 detik):
        python -m src.pipeline
  - Mode cepat untuk uji/demonstrasi langsung di kelas (~10-15 detik):
        python -m src.pipeline --fast
"""

from __future__ import annotations

import argparse
import json
import time
import matplotlib

matplotlib.use("Agg")

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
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
    cut_linkage_tree,
    evaluate_validation_stability,
    run_ahc_hyperparameter_search,
    run_kmeans_baseline,
    select_best_ahc_configuration,
)
from .preprocessing import deduplicate_dataset, evaluate_preprocessing_schemes
from .scratch_ahc import verify_scratch_vs_library
from .visualization import (
    plot_cluster_morphology_profiles,
    plot_correlation_heatmap,
    plot_dendrogram_comparison,
    plot_eda_distributions_and_outliers,
    plot_elbow_wss_comparison,
    plot_linkage_and_baseline_metrics,
    plot_posthoc_variety_comparison,
    plot_silhouette_and_pca_clusters,
    plot_tuning_heatmap,
    plot_unlabeled_pca_exploration,
)


def run_full_pipeline(fast_mode: bool = False, fast_max_rows: int = 3500) -> dict[str, object]:
    """Menjalankan seluruh alur proyek secara berurutan dan menyimpan semua artefak."""
    t_start = time.perf_counter()
    ensure_output_dirs()

    mode_str = f"MODE CEPAT (Subsample n={fast_max_rows})" if fast_mode else "MODE PENUH (Seluruh Data Bersih)"
    print("=" * 80)
    print(f"PJBL MACHINE LEARNING - METODE 11: AGGLOMERATIVE CLUSTERING [{mode_str}]")
    print("=" * 80)

    # 1. PEMUATAN DATA & INSPEKSI AWAL (EDA)
    print("\n[1/7] Memuat Dry Bean Dataset & menjalankan pemeriksaan kualitas data...")
    df_raw = load_dry_bean_dataset(prefer_arff=True)
    quality_info = inspect_data_quality(df_raw)
    print(
        f"      Observasi awal : {quality_info['n_rows']:,} | "
        f"Fitur : {quality_info['n_features']} | "
        f"Missing : {quality_info['missing_total']} | "
        f"Duplikat fitur : {quality_info['duplicate_feature_rows']}"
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

    # 2. PRA-PEMROSESAN, SELEKSI SCALER KONSISTEN & PEMBAGIAN BEBAS DATA LEAKAGE
    print("\n[2/7] Deduplikasi, perbandingan objektif StandardScaler vs RobustScaler, & Split 80:20...")
    df_clean, n_removed = deduplicate_dataset(df_raw)
    if fast_mode and len(df_clean) > fast_max_rows:
        df_work = df_clean.sample(n=fast_max_rows, random_state=RANDOM_STATE).reset_index(
            drop=True
        )
    else:
        df_work = df_clean

    X_work, y_ref_work = split_features_and_reference(df_work)
    prep_comp_df, splits_cache, winning_16_key = evaluate_preprocessing_schemes(
        X_work, y_ref_work, random_state=RANDOM_STATE
    )
    prep_comp_df.to_csv(
        TABLES_DIR / "03_preprocessing_scheme_comparison.csv", index=False
    )

    # KONSISTENSI METODOLOGI: gunakan skema scaler 16-fitur yang menang secara empiris
    # pada tabel evaluasi internal (RobustScaler unggul karena tahan terhadap 4-6% outlier IQR).
    primary_split = splits_cache[winning_16_key]
    print(
        f"      Duplikat dihapus : {n_removed} baris -> Data bersih : {len(df_clean):,} baris\n"
        f"      Skema terpilih   : {winning_16_key} (Scaler = {primary_split.scaler_name.upper()}, "
        f"Train = {len(primary_split.X_train_raw):,}, Val = {len(primary_split.X_val_raw):,})"
    )
    print(prep_comp_df.to_string(index=False))

    plot_unlabeled_pca_exploration(primary_split.X_train_scaled)

    # 3. VERIFIKASI ALGORITMA INTI DARI NOL (FROM SCRATCH) - POIN NILAI TAMBAH
    print("\n[3/7] Memverifikasi implementasi AHC From Scratch (NumPy) terhadap scikit-learn...")
    scratch_df = verify_scratch_vs_library(
        primary_split.X_train_scaled,
        sample_size=250,
        n_clusters=5,
        random_state=RANDOM_STATE,
    )
    scratch_df.to_csv(
        TABLES_DIR / "04_scratch_vs_sklearn_verification.csv", index=False
    )
    print(scratch_df.to_string(index=False))

    # 4. ANALISIS STRUKTUR HIERARKI SCIPY, DENDROGRAM & COPHENETIC CORRELATION
    print("\n[4/7] Menghitung matriks hierarki SciPy & Cophenetic Correlation (CPCC)...")
    cpcc_n = 2000 if fast_mode else 3500
    linkage_matrices, cpcc_df = compute_scipy_hierarchies_and_cpcc(
        primary_split.X_train_scaled,
        metric="euclidean",
        cpcc_max_samples=cpcc_n,
        random_state=RANDOM_STATE,
    )
    cpcc_df.to_csv(
        TABLES_DIR / "05_cophenetic_correlation_comparison.csv", index=False
    )
    print(
        cpcc_df[
            [
                "linkage",
                "cophenetic_correlation",
                "linkage_fit_time_sec",
                "cpcc_eval_time_sec",
                "height_scale_definition",
            ]
        ].to_string(index=False)
    )

    # 5. HYPERPARAMETER TUNING AHC, KURVA ELBOW WSS, & BASELINE K-MEANS
    print("\n[5/7] Menjalankan Grid Search AHC (90 konfigurasi) & Baseline K-Means (k=2..10)...")
    sil_sample = 2000 if fast_mode else 3000
    ahc_tuning_df, all_trees = run_ahc_hyperparameter_search(
        primary_split.X_train_scaled,
        precomputed_euclidean_Z=linkage_matrices,
        silhouette_sample_size=sil_sample,
        random_state=RANDOM_STATE,
    )
    ahc_tuning_df.to_csv(
        TABLES_DIR / "06_ahc_hyperparameter_grid_results.csv", index=False
    )

    kmeans_df = run_kmeans_baseline(
        primary_split.X_train_scaled,
        silhouette_sample_size=sil_sample,
        random_state=RANDOM_STATE,
    )
    kmeans_df.to_csv(TABLES_DIR / "07_kmeans_baseline_results.csv", index=False)

    # KONSISTENSI MODEL FINAL: dipilih 100% dari hasil tuning internal + Elbow WSS (TANPA hardcode k=7!)
    best_selection = select_best_ahc_configuration(ahc_tuning_df)
    elbow_k = int(best_selection["elbow_k_ward"])
    global_best = best_selection["global_best"]
    selected_final = best_selection["selected_final"]

    final_linkage = str(selected_final["linkage"])
    final_metric = str(selected_final["metric"])
    final_k = int(selected_final["n_clusters"])

    print(
        f"      Titik Siku Matematis (Kneedle Elbow WSS) : k = {elbow_k}\n"
        f"      Puncak Silhouette Makro (Global k>=2)    : {global_best['linkage']} + "
        f"{global_best['metric']} (k={global_best['n_clusters']}, Sil={global_best['silhouette']:.4f})\n"
        f"      MODEL UTAMA TERPILIH (Hasil Tuning)      : {final_linkage} + {final_metric} "
        f"(k={final_k}, Sil={selected_final['silhouette']:.4f}, DBI={selected_final['davies_bouldin']:.4f})"
    )

    # Render Dendrogram (aman dari RecursionError), Kurva Elbow WSS, & Kurva Tuning
    plot_dendrogram_comparison(linkage_matrices, cpcc_df, target_k=final_k)
    plot_elbow_wss_comparison(ahc_tuning_df, kmeans_df, elbow_k=elbow_k)
    plot_linkage_and_baseline_metrics(ahc_tuning_df, kmeans_df)
    plot_tuning_heatmap(ahc_tuning_df)

    # Perbandingan Head-to-Head keempat metode linkage + K-Means pada:
    # (a) k = final_k (model terpilih murni dari tuning internal), dan
    # (b) k = 7 (benchmark referensi domain 7 varietas kacang terdaftar, dicatat eksplisit post-hoc)
    def _build_head_to_head_table(eval_k: int, tag: str) -> pd.DataFrame:
        h_rows: list[dict[str, object]] = []
        for method in ("ward", "complete", "average", "single"):
            lbl = cut_linkage_tree(linkage_matrices[method], n_clusters=eval_k)
            int_m = compute_cluster_internal_metrics(
                primary_split.X_train_scaled, lbl, silhouette_sample_size=None
            )
            ext_m = evaluate_external_posthoc(primary_split.y_train_ref, lbl)
            h_rows.append(
                {
                    "comparison_context": tag,
                    "method": f"AHC ({method.capitalize()})",
                    "n_clusters": eval_k,
                    **int_m,
                    "posthoc_ARI": ext_m["adjusted_rand_index"],
                    "posthoc_NMI": ext_m["normalized_mutual_info"],
                    "posthoc_purity": ext_m["cluster_purity"],
                }
            )
        km_lbl = KMeans(
            n_clusters=eval_k, n_init=10, random_state=RANDOM_STATE
        ).fit_predict(primary_split.X_train_scaled)
        km_int = compute_cluster_internal_metrics(
            primary_split.X_train_scaled, km_lbl, silhouette_sample_size=None
        )
        km_ext = evaluate_external_posthoc(primary_split.y_train_ref, km_lbl)
        h_rows.append(
            {
                "comparison_context": tag,
                "method": "K-Means (Baseline)",
                "n_clusters": eval_k,
                **km_int,
                "posthoc_ARI": km_ext["adjusted_rand_index"],
                "posthoc_NMI": km_ext["normalized_mutual_info"],
                "posthoc_purity": km_ext["cluster_purity"],
            }
        )
        return pd.DataFrame(h_rows)

    tuned_h2h_df = _build_head_to_head_table(
        final_k, f"Unsupervised Tuned Optimal (k={final_k})"
    )
    tuned_h2h_df.to_csv(
        TABLES_DIR / "08_head_to_head_tuned_model_comparison.csv", index=False
    )

    domain_k7_df = _build_head_to_head_table(
        7, "Domain Reference 7 Varieties (k=7, Post-Hoc Benchmark Only)"
    )
    domain_k7_df.to_csv(
        TABLES_DIR / "08b_domain_reference_k7_comparison.csv", index=False
    )

    print(f"\n      Perbandingan Head-to-Head pada Hasil Tuning (k={final_k}):")
    print(
        tuned_h2h_df[
            [
                "method",
                "n_clusters",
                "wss_inertia",
                "silhouette",
                "davies_bouldin",
                "normalized_entropy",
                "is_degenerate_chaining",
                "posthoc_ARI",
                "posthoc_NMI",
            ]
        ].to_string(index=False)
    )

    # 6. EVALUASI MENDALAM, STABILITAS SIMETRIS (AHC & K-MEANS), PROFIL & POST-HOC (TRAIN & VAL)
    print("\n[6/7] Mengevaluasi stabilitas validasi (AHC & K-Means), profil morfologi, & post-hoc...")
    train_labels_final = cut_linkage_tree(
        all_trees[(final_linkage, final_metric)], n_clusters=final_k
    )
    km_train_final = KMeans(
        n_clusters=final_k, n_init=10, random_state=RANDOM_STATE
    ).fit_predict(primary_split.X_train_scaled)

    # Uji stabilitas validasi secara SIMETRIS untuk AHC Terpilih DAN K-Means Baseline
    stab_ahc_tuned = evaluate_validation_stability(
        primary_split.X_train_scaled,
        train_labels_final,
        primary_split.X_val_scaled,
        model_type="ahc",
        linkage_name=final_linkage,
        metric_name=final_metric,
        n_clusters=final_k,
    )
    stab_km_tuned = evaluate_validation_stability(
        primary_split.X_train_scaled,
        km_train_final,
        primary_split.X_val_scaled,
        model_type="kmeans",
        linkage_name="kmeans_centroid",
        metric_name="euclidean",
        n_clusters=final_k,
    )

    # Sertakan juga uji stabilitas pada benchmark referensi domain k=7 (AHC Ward & K-Means)
    ward_k7_train = cut_linkage_tree(linkage_matrices["ward"], n_clusters=7)
    km_k7_train = KMeans(
        n_clusters=7, n_init=10, random_state=RANDOM_STATE
    ).fit_predict(primary_split.X_train_scaled)
    stab_ahc_k7 = evaluate_validation_stability(
        primary_split.X_train_scaled,
        ward_k7_train,
        primary_split.X_val_scaled,
        model_type="ahc",
        linkage_name="ward",
        metric_name="euclidean",
        n_clusters=7,
    )
    stab_km_k7 = evaluate_validation_stability(
        primary_split.X_train_scaled,
        km_k7_train,
        primary_split.X_val_scaled,
        model_type="kmeans",
        linkage_name="kmeans_centroid",
        metric_name="euclidean",
        n_clusters=7,
    )

    stability_rows = [
        {k: v for k, v in rep.items() if not isinstance(v, np.ndarray)}
        for rep in (stab_ahc_tuned, stab_km_tuned, stab_ahc_k7, stab_km_k7)
    ]
    stability_df = pd.DataFrame(stability_rows)
    stability_df.to_csv(
        TABLES_DIR / "09_validation_stability_results.csv", index=False
    )

    # Profil morfologi & ANOVA Eta-Squared untuk Model Utama Terpilih (hasil tuning)
    profile_raw_df, profile_z_df = build_cluster_profiles(
        primary_split.X_train_raw,
        primary_split.X_train_scaled,
        train_labels_final,
        primary_split.feature_names,
    )
    profile_raw_df.to_csv(
        TABLES_DIR / "10_cluster_profiles_raw_units.csv", index=False
    )
    profile_z_df.reset_index().to_csv(
        TABLES_DIR / "11_cluster_profiles_zscore.csv", index=False
    )

    feat_imp_df = compute_feature_importance_anova(
        primary_split.X_train_scaled,
        train_labels_final,
        primary_split.feature_names,
    )
    feat_imp_df.to_csv(
        TABLES_DIR / "12_feature_discriminative_anova.csv", index=False
    )

    # Evaluasi Eksternal Post-Hoc pada DATA LATIH (80%) DAN DATA VALIDASI (20%) untuk AHC & K-Means
    ph_ahc_train = evaluate_external_posthoc(
        primary_split.y_train_ref, train_labels_final
    )
    ph_ahc_val = evaluate_external_posthoc(
        primary_split.y_val_ref, stab_ahc_tuned["val_labels_independent"]
    )
    ph_km_train = evaluate_external_posthoc(
        primary_split.y_train_ref, km_train_final
    )
    ph_km_val = evaluate_external_posthoc(
        primary_split.y_val_ref, stab_km_tuned["val_labels_independent"]
    )
    ph_ward7_train = evaluate_external_posthoc(
        primary_split.y_train_ref, ward_k7_train
    )
    ph_ward7_val = evaluate_external_posthoc(
        primary_split.y_val_ref, stab_ahc_k7["val_labels_independent"]
    )

    posthoc_summary_df = pd.DataFrame(
        [
            {
                "model": f"AHC Terpilih ({final_linkage.capitalize()}, k={final_k})",
                "split": "Train (80%)",
                "ARI": ph_ahc_train["adjusted_rand_index"],
                "NMI": ph_ahc_train["normalized_mutual_info"],
                "V_Measure": ph_ahc_train["v_measure"],
                "Purity": ph_ahc_train["cluster_purity"],
            },
            {
                "model": f"AHC Terpilih ({final_linkage.capitalize()}, k={final_k})",
                "split": "Validation (20%)",
                "ARI": ph_ahc_val["adjusted_rand_index"],
                "NMI": ph_ahc_val["normalized_mutual_info"],
                "V_Measure": ph_ahc_val["v_measure"],
                "Purity": ph_ahc_val["cluster_purity"],
            },
            {
                "model": f"K-Means Baseline (k={final_k})",
                "split": "Train (80%)",
                "ARI": ph_km_train["adjusted_rand_index"],
                "NMI": ph_km_train["normalized_mutual_info"],
                "V_Measure": ph_km_train["v_measure"],
                "Purity": ph_km_train["cluster_purity"],
            },
            {
                "model": f"K-Means Baseline (k={final_k})",
                "split": "Validation (20%)",
                "ARI": ph_km_val["adjusted_rand_index"],
                "NMI": ph_km_val["normalized_mutual_info"],
                "V_Measure": ph_km_val["v_measure"],
                "Purity": ph_km_val["cluster_purity"],
            },
            {
                "model": "AHC Referensi Domain (Ward, k=7)",
                "split": "Train (80%)",
                "ARI": ph_ward7_train["adjusted_rand_index"],
                "NMI": ph_ward7_train["normalized_mutual_info"],
                "V_Measure": ph_ward7_train["v_measure"],
                "Purity": ph_ward7_train["cluster_purity"],
            },
            {
                "model": "AHC Referensi Domain (Ward, k=7)",
                "split": "Validation (20%)",
                "ARI": ph_ward7_val["adjusted_rand_index"],
                "NMI": ph_ward7_val["normalized_mutual_info"],
                "V_Measure": ph_ward7_val["v_measure"],
                "Purity": ph_ward7_val["cluster_purity"],
            },
        ]
    )
    posthoc_summary_df.to_csv(
        TABLES_DIR / "13_posthoc_train_vs_val_summary.csv", index=False
    )
    ph_ahc_train["contingency_counts"].to_csv(
        TABLES_DIR / "14_posthoc_contingency_counts.csv"
    )
    ph_ahc_train["contingency_row_pct"].to_csv(
        TABLES_DIR / "15_posthoc_contingency_row_pct.csv"
    )
    ph_ahc_train["cluster_majority_df"].to_csv(
        TABLES_DIR / "16_posthoc_cluster_dominant_variety.csv", index=False
    )

    final_label_str = (
        f"Agglomerative Clustering ({final_linkage.capitalize()} Linkage, "
        f"{final_metric}, k={final_k}, Scaler={primary_split.scaler_name.capitalize()})"
    )
    plot_silhouette_and_pca_clusters(
        primary_split.X_train_scaled,
        train_labels_final,
        title_suffix=final_label_str,
    )
    plot_cluster_morphology_profiles(
        profile_z_df, feat_imp_df, primary_split.feature_names
    )
    plot_posthoc_variety_comparison(
        ph_ahc_train["contingency_row_pct"],
        primary_split.X_train_scaled,
        primary_split.y_train_ref,
        model_label=f"Model Tuning Unsupervised: {final_linkage.capitalize()} Linkage (k={final_k})",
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
        "fast_mode": fast_mode,
        "selected_scheme_key": winning_16_key,
        "scaler_name": primary_split.scaler_name,
        "feature_names": primary_split.feature_names,
        "scaler": primary_split.scaler,
        "pca_2d": pca_2d,
        "elbow_k_ward": elbow_k,
        "final_linkage": final_linkage,
        "final_metric": final_metric,
        "final_k": final_k,
        "cluster_centroids_scaled": centroids_scaled,
        "cluster_profiles_raw": profile_raw_df,
        "cluster_profiles_z": profile_z_df,
        "cluster_majority_df": ph_ahc_train["cluster_majority_df"],
    }
    joblib.dump(artifact_bundle, MODELS_DIR / "ahc_drybean_bundle.joblib")

    total_runtime = round(time.perf_counter() - t_start, 2)
    summary_json = {
        "execution_mode": "fast" if fast_mode else "full",
        "total_runtime_sec": total_runtime,
        "dataset": {
            "raw_rows": quality_info["n_rows"],
            "duplicates_removed": n_removed,
            "clean_rows": int(len(df_clean)),
            "active_rows": int(len(df_work)),
            "train_rows": int(len(primary_split.X_train_raw)),
            "val_rows": int(len(primary_split.X_val_raw)),
            "n_features": len(primary_split.feature_names),
            "selected_scaler": primary_split.scaler_name,
        },
        "elbow_k_ward": elbow_k,
        "global_best_internal": global_best,
        "selected_final_model": selected_final,
        "cophenetic_correlation": cpcc_df.to_dict(orient="records"),
        "tuned_head_to_head": tuned_h2h_df.to_dict(orient="records"),
        "domain_k7_reference": domain_k7_df.to_dict(orient="records"),
        "validation_stability": stability_rows,
        "posthoc_train_vs_val": posthoc_summary_df.to_dict(orient="records"),
    }
    with (MODELS_DIR / "experiment_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print("\n" + "=" * 80)
    print(f"SELESAI dalam {total_runtime:.2f} detik! Seluruh luaran tersimpan lengkap di outputs/:")
    print(f"  - Grafik  : {FIGURES_DIR}")
    print(f"  - Tabel   : {TABLES_DIR}")
    print(f"  - Model   : {MODELS_DIR}")
    print("=" * 80)
    return summary_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline Agglomerative Hierarchical Clustering Dry Bean Dataset"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Jalankan mode cepat pada subsample deterministik (n=3500) untuk demo kilat.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=3500,
        help="Ukuran subsample saat --fast diaktifkan (default: 3500).",
    )
    args = parser.parse_args()
    run_full_pipeline(fast_mode=args.fast, fast_max_rows=args.max_rows)


if __name__ == "__main__":
    main()
