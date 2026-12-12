# Pengelompokan Varietas Kacang Kering Berdasarkan Fitur Morfologi Menggunakan Agglomerative Hierarchical Clustering dengan Perbandingan Metode Linkage

Repositori implementasi **Tugas Project-Based Learning (PjBL) Mata Kuliah Machine Learning — Metode 11 (Hierarchical Clustering)**.

Proyek ini mengimplementasikan pengelompokan tanpa label (*unsupervised clustering*) terhadap **13.611 butir kacang kering** (**13.543 baris bersih** setelah deduplikasi) berdasarkan **16 fitur morfologi citra** menggunakan **Agglomerative Hierarchical Clustering (AHC)** dengan perbandingan empat metode *linkage* (**Ward**, **Complete**, **Average**, dan **Single**), disertai kurva **Elbow WSS/Inertia**, penyetelan hiperparameter sistematis, model pembanding (*baseline* **K-Means**), verifikasi algoritma inti **AHC dari nol (*From Scratch*)** menggunakan NumPy, serta aplikasi demonstrasi interaktif **Streamlit**.

---

## 1. Struktur Direktori Proyek

```text
machine-learning/
├── DryBeanDataset/
│   ├── Dry_Bean_Dataset.arff                  # Dataset utama format ARFF (13.611 baris, 17 atribut)
│   ├── Dry_Bean_Dataset.xlsx                  # Dataset format Excel
│   └── Dry_Bean_Dataset.txt                   # Dokumentasi asli pembuat dataset (UCI)
├── data/
│   └── data_dictionary.md                     # Kamus data lengkap (16 fitur, rumus, sumber, lisensi CC BY 4.0)
├── notebooks/
│   └── Pengelompokan_Kacang_Kering_AHC_Linkage.ipynb  # Notebook utama end-to-end (beserta output tereksekusi)
├── src/
│   ├── __init__.py                            # Ekspor konfigurasi paket
│   ├── config.py                              # Konstanta global (RANDOM_STATE = 42) & path direktori
│   ├── data_loader.py                         # Pemuat data (.arff/.xlsx) & inspeksi kualitas data (EDA)
│   ├── preprocessing.py                       # Deduplikasi, evaluasi Robust vs Standard Scaler, & Split 80:20
│   ├── scratch_ahc.py                         # Implementasi inti AHC From Scratch (NumPy - Nilai Tambah)
│   ├── modeling.py                            # Hierarki SciPy (CPCC), WSS/Elbow Kneedle, Grid Search, K-Means, Stabilitas
│   ├── evaluation.py                          # Profil morfologi berbasis SD, ANOVA Eta-Squared, & evaluasi Post-Hoc
│   ├── visualization.py                       # Generator 10 grafik beresolusi tinggi (aman dari RecursionError)
│   └── pipeline.py                            # Orkestrator eksekusi otomatis penuh maupun mode cepat (--fast)
├── outputs/
│   ├── figures/                               # 10 grafik PNG (EDA, Dendrogram, Elbow WSS, Tuning, Silhouette, Profil)
│   ├── tables/                                # 17 tabel CSV hasil eksperimen, stabilitas, & post-hoc
│   └── models/                                # Artefak model terlatih (ahc_drybean_bundle.joblib & experiment_summary.json)
├── app.py                                     # Aplikasi demo interaktif Streamlit (demonstrasi live presentasi)
├── requirements.txt                           # Daftar versi pustaka Python yang dibutuhkan
└── README.md                                  # Panduan instalasi & cara menjalankan proyek
```

---

## 2. Metodologi & Kepatuhan Anti-Data Leakage

1. **Perlakuan Dataset Tanpa Label (*Pure Unsupervised*)**:
   - Atribut `Class` (7 varietas terdaftar) **dipisahkan (`drop`) sebelum pra-pemrosesan, pemodelan, dan penyetelan hiperparameter**.
   - Pemilihan model terbaik ditentukan **100% dari metrik internal** (deteksi titik siku matematis *Kneedle* pada kurva *Within-Cluster Sum of Squares / WSS*, *Silhouette Score*, *Davies-Bouldin Index*, *Calinski-Harabasz Index*, serta *Normalized Shannon Cluster Entropy* untuk menyaring efek *chaining*), **tanpa mengunci jumlah klaster ke `k = 7`**. Perbandingan pada `k = 7` disajikan secara terpisah dan eksplisit semata-mata sebagai *benchmark referensi domain post-hoc*.
2. **Pemilihan Scaler & Pencegahan Kebocoran Data (*Anti-Data Leakage*)**:
   - Dataset dibagi secara acak murni menjadi **Data Latih (80%)** dan **Data Validasi/Uji (20%)** dengan `RANDOM_STATE = 42`.
   - Karena beberapa fitur morfologi (`Area`, `Eccentricity`, `Solidity`, `ShapeFactor4`) memiliki kemencengan tinggi dan 4–6% pencilan IQR alami yang tidak boleh dihapus, perbandingan internal membuktikan **`RobustScaler` (berbasis median & IQR)** lebih unggul dibanding `StandardScaler`, dan digunakan secara konsisten di seluruh *pipeline* serta aplikasi demo. Parameter scaler **hanya di-`fit` pada Data Latih**.
3. **Keadilan Evaluasi CPCC & Uji Stabilitas Simetris**:
   - Waktu konstruksi pohon hierarki (`linkage_fit_time_sec`) dicatat terpisah dari waktu evaluasi *Cophenetic Correlation* (`cpcc_eval_time_sec`), disertai penjelasan bahwa tinggi penggabungan *Ward* berskala kenaikan varians ($\Delta\text{SSE}$) sehingga tidak sebanding langsung pada metrik jarak ultrametrik CPCC.
   - Uji stabilitas struktur klaster dan evaluasi *post-hoc* dijalankan secara **simetris** baik pada **Model Utama AHC** maupun **Baseline K-Means**, baik pada **Data Latih (80%)** maupun **Data Validasi (20%)**.

---

## 3. Panduan Instalasi

Pastikan **Python 3.11+** telah terpasang. Buka terminal (**CMD** atau **PowerShell**) di folder proyek ini, lalu jalankan:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(Jika pustaka sudah terpasang langsung pada Python sistem, cukup jalankan `pip install -r requirements.txt`).*

---

## 4. Cara Menjalankan Kode Program

### Cara 1 — Menjalankan Seluruh Pipeline Otomatis *(Menghasilkan Semua Grafik, Tabel, & Model)*
- **Eksekusi Penuh Seluruh Dataset** (~1 menit):
  ```bat
  python -m src.pipeline
  ```
- **Mode Cepat (`--fast`, Subsample Deterministik `n = 3.500`)** (~10–15 detik, praktis untuk uji langsung saat penilaian):
  ```bat
  python -m src.pipeline --fast
  ```

### Cara 2 — Menjalankan Aplikasi Demo Interaktif Streamlit *(Demonstrasi Langsung Presentasi)*
```bat
streamlit run app.py
```
Antarmuka interaktif akan terbuka di `http://localhost:8501` dengan 5 tab lengkap, termasuk pengaturan langsung metode *linkage*, metrik jarak, pemotongan dendrogram, verifikasi algoritma *from scratch*, serta simulator biji kacang baru yang konsisten secara persamaan geometri fisik.

### Cara 3 — Menjalankan Jupyter Notebook (*Run All*)
Buka [`notebooks/Pengelompokan_Kacang_Kering_AHC_Linkage.ipynb`](notebooks/Pengelompokan_Kacang_Kering_AHC_Linkage.ipynb) di **VS Code** atau **Jupyter Lab**, lalu klik **Run All**, atau eksekusi ulang otomatis melalui terminal:
```bat
jupyter-execute notebooks\Pengelompokan_Kacang_Kering_AHC_Linkage.ipynb --inplace
```

---

## 5. Daftar Luaran di Folder `outputs/`

- **Grafik (`outputs/figures/`)**:
  - `01_eda_distributions_outliers.png` — Sebaran Z-score, pencilan IQR, dan ketimpangan skala fitur.
  - `02_eda_correlation_heatmap.png` — Matriks korelasi Pearson 16 fitur morfologi.
  - `03_eda_pca_unlabeled.png` — Proyeksi PCA 2D dan kontur kepadatan alami tanpa label.
  - `04_dendrogram_comparison_4linkages.png` — Perbandingan *Truncated Dendrogram* 4 metode *linkage* (bebas `RecursionError`).
  - `05a_elbow_wss_curve.png` — Kurva *Elbow* (*Within-Cluster Sum of Squares / Inertia*) AHC vs *Baseline* K-Means.
  - `05_linkage_metrics_across_k.png` — Kurva *Silhouette*, *Davies-Bouldin*, *Calinski-Harabasz*, & *Normalized Shannon Entropy*.
  - `06_tuning_heatmap_linkage_metric.png` — *Heatmap* ruang pencarian hiperparameter (`linkage` × `metric` × `k`).
  - `07_silhouette_analysis_best_ahc.png` — Plot pisau *Silhouette* per klaster & proyeksi PCA 2D model terpilih hasil tuning.
  - `08_cluster_morphology_profiles.png` — Profil Z-score populasi tiap klaster & daya pembeda fitur (*ANOVA Eta-Squared*).
  - `09_posthoc_variety_contingency.png` — Matriks kontingensi *post-hoc* terhadap 7 varietas asli.
- **Tabel (`outputs/tables/01_*.csv` s.d. `16_*.csv`)** & **Bundel Model (`outputs/models/ahc_drybean_bundle.joblib`, `experiment_summary.json`)**.

---

## 6. Referensi Utama (Format APA)

- Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507. https://doi.org/10.1016/j.compag.2020.105507
- Murtagh, F., & Contreras, P. (2012). Algorithms for hierarchical clustering: An overview. *WIREs Data Mining and Knowledge Discovery*, 2(1), 86–97. https://doi.org/10.1002/widm.53
- Sokal, R. R., & Rohlf, F. J. (1962). The comparison of dendrograms by objective methods. *Taxon*, 11(2), 33–40.
- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association*, 58(301), 236–244.
