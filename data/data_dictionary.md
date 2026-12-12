# Data Dictionary — Dry Bean Dataset

Dokumen ini memuat metadata sumber, lisensi, etika data, serta kamus fitur lengkap untuk dataset yang digunakan pada proyek **Pengelompokan Varietas Kacang Kering Berdasarkan Fitur Morfologi Menggunakan Agglomerative Hierarchical Clustering dengan Perbandingan Metode Linkage**.

---

## 1. Informasi Umum & Sumber Dataset

| Aspek | Keterangan |
| :--- | :--- |
| **Nama Dataset** | Dry Bean Dataset |
| **Pembuat / Peneliti** | Murat Koklu & Ilker Ali Ozkan (Faculty of Technology, Selcuk University, Konya, Turkey) |
| **Sumber Repositori** | UCI Machine Learning Repository — [https://archive.ics.uci.edu/dataset/602/dry+bean+dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) |
| **DOI Dataset / Publikasi** | Dataset DOI: `10.24432/C50S4B` \| Jurnal: [https://doi.org/10.1016/j.compag.2020.105507](https://doi.org/10.1016/j.compag.2020.105507) |
| **Lisensi** | **Creative Commons Attribution 4.0 International (CC BY 4.0)** — bebas digunakan dan dibagikan untuk keperluan akademik/penelitian dengan mencantumkan atribusi sumber. |
| **Tanggal Akses Lokal** | 12 Desember 2026 (tersimpan lokal pada folder `DryBeanDataset/`) |
| **Berkas Dataset Lokal** | `Dry_Bean_Dataset.arff`, `Dry_Bean_Dataset.xlsx`, dan `Dry_Bean_Dataset.txt` |
| **Jumlah Observasi (Baris)** | **13.611** butir kacang kering (*before deduplication*) |
| **Jumlah Atribut** | **17 kolom** — terdiri atas **16 fitur morfologi numerik** (12 fitur dimensi & geometri + 4 fitur *shape factor*) dan **1 kolom label referensi** (`Class`) |
| **Nilai Hilang (*Missing Values*)** | Tidak ada (`0` *missing values* menurut dokumentasi dan hasil pemeriksaan) |
| **Kepatuhan Etika & UU PDP** | Dataset berisi pengukuran citra biji tanaman pertanian (objek non-manusia) dan **tidak memuat data pribadi atau identitas sensitif**, sehingga sepenuhnya patuh terhadap UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP). |

### Sitasi Ilmiah (Format APA)
> Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507. https://doi.org/10.1016/j.compag.2020.105507

---

## 2. Perlakuan Atribut pada Tugas Klastering (*Unsupervised Learning*)

Sesuai kaidah *Unsupervised Learning* pada proyek **Metode 11 — Hierarchical Clustering**:
1. **16 Fitur Morfologi (`X`)**: Digunakan sebagai input eksplorasi, pra-pemrosesan, pemodelan `AgglomerativeClustering` (perbandingan *linkage*), penyetelan hiperparameter, dan model pembanding (*baseline* `K-Means`).
2. **Atribut `Class` (`y_ref`)**: **Dihapus/dipisahkan (`drop`) sebelum pra-pemrosesan dan pemodelan.** Label ini sama sekali tidak digunakan saat *scaling*, *training*, maupun pemilihan hiperparameter terbaik (pemilihan model murni menggunakan metrik internal seperti *Silhouette Score*, *Davies-Bouldin Index*, *Calinski-Harabasz Index*, dan *Cophenetic Correlation Coefficient*). Atribut `Class` hanya dipakai pada tahap akhir (**analisis *post-hoc***) untuk mengevaluasi sejauh mana pengelompokan morfologi alami bersesuaian dengan 7 varietas kacang terdaftar.

---

## 3. Deskripsi Lengkap Setiap Fitur (17 Atribut)

> **Catatan Nama Kolom Asli**: Pada berkas asli UCI (`Dry_Bean_Dataset.arff` dan `Dry_Bean_Dataset.xlsx`), fitur ke-5 tertulis `AspectRation` (terdapat *typo* huruf `n` dari pembuat dataset) dan fitur ke-11 tertulis `roundness` (huruf kecil). Modul `src/data_loader.py` menormalisasi nama kolom menjadi `AspectRatio` dan `Roundness` agar konsisten, sembari mendokumentasikan pemetaan aslinya.

| No | Nama Kolom Standar (Nama Asli di File) | Simbol | Kategori Fitur | Tipe Data | Satuan / Skala | Deskripsi & Rumus Morfologi |
| :-: | :--- | :-: | :--- | :--- | :--- | :--- |
| 1 | `Area` (`Area`) | $A$ | Dimensi Ukuran | Integer | Piksel ($px^2$) | Luas zona biji kacang dan jumlah piksel di dalam batas kontur biji. |
| 2 | `Perimeter` (`Perimeter`) | $P$ | Dimensi Ukuran | Float (Real) | Piksel ($px$) | Keliling biji kacang yang didefinisikan sebagai panjang garis tepi batas biji. |
| 3 | `MajorAxisLength` (`MajorAxisLength`) | $L$ | Dimensi Sumbu | Float (Real) | Piksel ($px$) | Jarak antara dua ujung garis terpanjang yang dapat ditarik melintasi biji kacang (sumbu utama elips). |
| 4 | `MinorAxisLength` (`MinorAxisLength`) | $l$ | Dimensi Sumbu | Float (Real) | Piksel ($px$) | Panjang garis terpanjang yang dapat ditarik melintasi biji kacang secara tegak lurus terhadap sumbu utama. |
| 5 | `AspectRatio` (`AspectRation`) | $K$ | Rasio Geometri | Float (Real) | Rasio tanpa dimensi ($\ge 1$) | Rasio aspek yang mendefinisikan hubungan pemanjangan biji: $K = L / l$. Semakin besar nilai $K$, biji semakin lonjong. |
| 6 | `Eccentricity` (`Eccentricity`) | $Ec$ | Rasio Geometri | Float (Real) | Rasio $[0, 1)$ | Eksentrisitas elips yang memiliki momen inersia sama dengan area biji ($0$ = lingkaran sempurna, mendekati $1$ = sangat memanjang). |
| 7 | `ConvexArea` (`ConvexArea`) | $C$ | Dimensi Ukuran | Integer | Piksel ($px^2$) | Jumlah piksel dalam poligon cembung (*convex hull*) terkecil yang dapat membungkus seluruh area biji kacang. |
| 8 | `EquivDiameter` (`EquivDiameter`) | $Ed$ | Dimensi Ukuran | Float (Real) | Piksel ($px$) | Diameter lingkaran yang memiliki luas sama dengan luas biji kacang: $Ed = \sqrt{4A / \pi}$. |
| 9 | `Extent` (`Extent`) | $Ex$ | Rasio Geometri | Float (Real) | Rasio $(0, 1]$ | Rasio jumlah piksel biji terhadap luas kotak pembatas (*bounding box*) yang memuatnya. |
| 10 | `Solidity` (`Solidity`) | $S$ | Rasio Geometri | Float (Real) | Rasio $(0, 1]$ | Tingkat kecembungan (*convexity*): rasio luas piksel biji terhadap luas poligon cembungnya ($S = A / C$). |
| 11 | `Roundness` (`roundness`) | $R$ | Rasio Geometri | Float (Real) | Rasio $(0, 1]$ | Tingkat kebulatan tepi objek yang dihitung dengan rumus: $R = \frac{4 \pi A}{P^2}$. |
| 12 | `Compactness` (`Compactness`) | $CO$ | Rasio Geometri | Float (Real) | Rasio $(0, 1]$ | Mengukur kekompakan/kebulatan objek berdasarkan diameter ekuivalen terhadap sumbu utama: $CO = Ed / L$. |
| 13 | `ShapeFactor1` (`ShapeFactor1`) | $SF1$ | Faktor Bentuk | Float (Real) | Rasio ($px^{-1}$) | Faktor bentuk ke-1 yang menghubungkan sumbu utama dengan luas biji: $SF1 = L / A$. |
| 14 | `ShapeFactor2` (`ShapeFactor2`) | $SF2$ | Faktor Bentuk | Float (Real) | Rasio ($px^{-1}$) | Faktor bentuk ke-2 yang menghubungkan sumbu minor dengan luas biji: $SF2 = l / A$. |
| 15 | `ShapeFactor3` (`ShapeFactor3`) | $SF3$ | Faktor Bentuk | Float (Real) | Rasio tanpa dimensi | Faktor bentuk ke-3 yang proporsional dengan kuadrat kekompakan: $SF3 = \frac{4A}{\pi L^2} = CO^2$. |
| 16 | `ShapeFactor4` (`ShapeFactor4`) | $SF4$ | Faktor Bentuk | Float (Real) | Rasio $(0, 1]$ | Faktor bentuk ke-4 yang membandingkan luas elips ideal terhadap luas biji aktual: $SF4 = \frac{A}{\frac{\pi}{4} L \cdot l}$. |
| 17 | `Class` (`Class`) | - | Label Referensi *(Post-Hoc)* | Kategorikal | 7 Kategori Teks | Varietas biologis kacang kering terdaftar: `SEKER`, `BARBUNYA`, `BOMBAY`, `CALI`, `HOROZ`, `SIRA`, dan `DERMASON`. |

---

## 4. Karakteristik Singkat 7 Varietas Referensi (Koklu & Ozkan, 2020)

Informasi agronomi ini digunakan sebagai acuan saat menafsirkan profil klaster morfologi yang ditemukan algoritma:
- **BOMBAY**: Berukuran sangat besar (*giant bean*), lonjong-membulat tebal, luas piksel jauh di atas seluruh varietas lain.
- **CALI**: Berukuran besar (terbesar kedua setelah *Bombay*), berbentuk lonjong memanjang menyerupai ginjal.
- **BARBUNYA**: Berukuran sedang-besar, berbentuk oval agak lebar dengan kebulatan sedang.
- **HOROZ**: Berukuran sedang, tetapi memiliki rasio aspek ($L/l$) paling tinggi (paling ramping/memanjang silindris).
- **SEKER**: Berukuran kecil-sedang dengan tingkat kebulatan (*Roundness* & *Compactness*) paling tinggi (mendekati bulat).
- **SIRA**: Berukuran kecil-sedang, oval halus; secara visual memiliki kemiripan dimensi cukup dekat dengan *Dermason* dan *Seker*.
- **DERMASON**: Varietas dengan jumlah sampel terbanyak, berukuran paling kecil, pipih-oval.
