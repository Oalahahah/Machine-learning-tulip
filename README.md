# Pengelompokan Varietas Kacang Kering Berdasarkan Fitur Morfologi Menggunakan Agglomerative Hierarchical Clustering dengan Perbandingan Metode Linkage

Repositori implementasi **Tugas Project-Based Learning (PjBL) Mata Kuliah Machine Learning — Metode 11 (Hierarchical Clustering)**.

Proyek ini mengimplementasikan pengelompokan (*unsupervised clustering*) terhadap **13.611 butir kacang kering** berdasarkan **16 fitur morfologi citra** menggunakan **Agglomerative Hierarchical Clustering (AHC)** dengan perbandingan empat metode *linkage* (**Ward**, **Complete**, **Average**, dan **Single**), disertai penyetelan hiperparameter sistematis, model pembanding (*baseline* **K-Means**), verifikasi algoritma inti **AHC dari nol (*From Scratch*)** dengan NumPy, serta aplikasi demonstrasi interaktif **Streamlit**.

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
│   └── Pengelompokan_Kacang_Kering_AHC_Linkage.ipynb  # Notebook utama end-to-end (dapat di-Run All)
├── src/
│   ├── __init__.py                            # Ekspor konfigurasi paket
│   ├── config.py                              # Konstanta global (RANDOM_STATE = 42) & path direktori
│   ├── data_loader.py                         # Pemuat data (.arff/.xlsx) & inspeksi kualitas data (EDA)
│   ├── preprocessing.py                       # Deduplikasi & pembagian Train/Validasi bebas data leakage
│   ├── scratch_ahc.py                         # Implementasi inti AHC From Scratch (NumPy - Nilai Tambah)
│   ├── modeling.py                            # Hierarki SciPy (CPCC), Grid Search AHC, Baseline K-Means, Uji Stabilitas
│   ├── evaluation.py                          # Profil morfologi klaster, ANOVA Eta-Squared, & evaluasi Post-Hoc
│   ├── visualization.py                       # Generator seluruh grafik beresolusi tinggi (220 DPI)
│   └── pipeline.py                            # Orkestrator eksekusi otomatis dari awal sampai akhir
├── outputs/
│   ├── figures/                               # Seluruh grafik PNG (EDA, Dendrogram, Tuning, Silhouette, Profil)
│   ├── tables/                                # Seluruh tabel CSV hasil eksperimen & evaluasi
│   └── models/                                # Artefak tersimpan (.joblib & experiment_summary.json)
├── app.py                                     # Aplikasi demo interaktif Streamlit (untuk live demo presentasi)
├── requirements.txt                           # Daftar versi pustaka Python yang dibutuhkan
└── README.md                                  # Panduan instalasi & cara menjalankan proyek
```

---

## 2. Dataset, Lisensi, dan Prinsip Anti-Data Leakage

- **Nama Dataset**: *Dry Bean Dataset* (Koklu & Ozkan, 2020)
- **Sumber**: UCI Machine Learning Repository — [https://archive.ics.uci.edu/dataset/602/dry+bean+dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) (DOI: `10.24432/C50S4B`)
- **Lisensi**: Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Detail Kamus Fitur**: Lihat [`data/data_dictionary.md`](data/data_dictionary.md)
- **Kepatuhan *Unsupervised Learning* & Anti-*Data Leakage***:
  1. Kolom label `Class` (7 varietas kacang terdaftar) **dipisahkan (`drop`) sebelum pra-pemrosesan dan pemodelan**. Pemilihan model terbaik murni didasarkan pada metrik internal (*Silhouette Score*, *Davies-Bouldin Index*, *Calinski-Harabasz Index*, dan *Cophenetic Correlation Coefficient*).
  2. Setelah penghapusan baris duplikat, data dibagi menjadi **Data Latih (80%)** dan **Data Validasi/Uji (20%)** dengan `RANDOM_STATE = 42`. Objek penskalaan (`StandardScaler` / `RobustScaler`) **hanya mempelajari parameter (`fit`) dari Data Latih**, kemudian diterapkan (`transform`) ke Data Validasi.

---

## 3. Panduan Instalasi & Persiapan Lingkungan

Pastikan **Python 3.11+** telah terpasang. Buka terminal (**PowerShell** atau **Command Prompt**) di direktori proyek ini, lalu jalankan:

### Opsi A: Menggunakan Virtual Environment (Disarankan)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Opsi B: Instalasi Langsung pada Python Sistem
```powershell
pip install -r requirements.txt
```

---

## 4. Cara Menjalankan Program

Terdapat **3 cara** untuk menjalankan kode program ini sesuai kebutuhan penilaian maupun demonstrasi presentasi:

### Cara 1 — Menjalankan Seluruh Pipeline Otomatis lewat Terminal *(Paling Cepat)*
Perintah ini menjalankan seluruh tahapan dari pemuatan data, EDA, pra-pemrosesan, verifikasi *from scratch*, perbandingan 4 *linkage*, *hyperparameter tuning*, *baseline* K-Means, evaluasi stabilitas, hingga penyimpanan seluruh grafik dan tabel di folder `outputs/`:

```powershell
python -m src.pipeline
```

### Cara 2 — Menjalankan Jupyter Notebook (*Run All*)
Buka berkas [`notebooks/Pengelompokan_Kacang_Kering_AHC_Linkage.ipynb`](notebooks/Pengelompokan_Kacang_Kering_AHC_Linkage.ipynb) menggunakan **VS Code (Jupyter Extension)** atau **Jupyter Lab / Notebook**, lalu klik **Run All**.

Untuk mengeksekusi ulang seluruh isi notebook secara otomatis lewat terminal:
```powershell
python -m nbclient --execute notebooks/Pengelompokan_Kacang_Kering_AHC_Linkage.ipynb --inplace
```

### Cara 3 — Menjalankan Demo Web Interaktif Streamlit *(Untuk Live Demo Presentasi)*
Untuk mendemonstrasikan model berjalan secara langsung saat presentasi kelas (mengubah metode *linkage*, metrik jarak, titik potong dendrogram `k`, verifikasi algoritma *from scratch*, dan simulator pemetaan biji kacang):

```powershell
streamlit run app.py
```
Setelah dijalankan, antarmuka web akan terbuka otomatis di peramban pada alamat `http://localhost:8501`.

---

## 5. Daftar Luaran Otomatis (`outputs/`)

Setelah `python -m src.pipeline` atau Notebook dijalankan, luaran berikut tersedia secara deterministik (`RANDOM_STATE = 42`):
- **Grafik (`outputs/figures/`)**:
  - `01_eda_distributions_outliers.png` — Sebaran Z-score, pencilan, dan ketimpangan skala 16 fitur.
  - `02_eda_correlation_heatmap.png` — Matriks korelasi Pearson (identifikasi multikolinearitas dimensi vs bentuk).
  - `03_eda_pca_unlabeled.png` — Proyeksi PCA 2D dan kontur kepadatan alami tanpa label.
  - `04_dendrogram_comparison_4linkages.png` — Perbandingan *Truncated Dendrogram* & nilai CPCC keempat metode *linkage*.
  - `05_linkage_metrics_across_k.png` — Kurva *Silhouette*, *Davies-Bouldin*, *Calinski-Harabasz*, & bukti *chaining effect* *Single Linkage* vs *Baseline* K-Means.
  - `06_tuning_heatmap_linkage_metric.png` — *Heatmap* ruang pencarian hiperparameter (`linkage` × `metric` × `k`).
  - `07_silhouette_analysis_best_ahc.png` — Plot pisau *Silhouette* per klaster & pemisahan klaster di ruang PCA 2D.
  - `08_cluster_morphology_profiles.png` — Profil morfologi Z-score tiap klaster & daya pembeda fitur (*ANOVA Eta-Squared*).
  - `09_posthoc_variety_contingency.png` — Matriks kontingensi *post-hoc* terhadap 7 varietas asli & analisis tumpang-tindih morfologi.
- **Tabel (`outputs/tables/01_*.csv` s.d. `15_*.csv`)**: Statistik deskriptif, perbandingan skema pra-pemrosesan, verifikasi *from scratch*, skor CPCC, hasil *Grid Search* lengkap, uji stabilitas validasi, dan profil klaster.
- **Model (`outputs/models/`)**: `ahc_drybean_bundle.joblib` dan `experiment_summary.json`.

---

## 6. Referensi Utama

- Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507. https://doi.org/10.1016/j.compag.2020.105507
- Murtagh, F., & Contreras, P. (2012). Algorithms for hierarchical clustering: An overview. *WIREs Data Mining and Knowledge Discovery*, 2(1), 86–97. https://doi.org/10.1002/widm.53
- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association*, 58(301), 236–244.
