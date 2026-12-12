"""
Konfigurasi global, konstanta reproduktifitas, dan path direktori proyek.
"""

from pathlib import Path

# Konstanta reproduktifitas wajib (Bagian 8 Poin 1 Panduan PjBL)
RANDOM_STATE: int = 42

# Path direktori utama
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_DIR: Path = PROJECT_ROOT / "DryBeanDataset"
ARFF_PATH: Path = DATASET_DIR / "Dry_Bean_Dataset.arff"
XLSX_PATH: Path = DATASET_DIR / "Dry_Bean_Dataset.xlsx"
TXT_PATH: Path = DATASET_DIR / "Dry_Bean_Dataset.txt"

DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"
MODELS_DIR: Path = OUTPUTS_DIR / "models"

# Pemetaan nama kolom asli dataset UCI (mengoreksi typo 'AspectRation' & 'roundness')
COLUMN_RENAME_MAP: dict[str, str] = {
    "AspectRation": "AspectRatio",
    "roundness": "Roundness",
}

# Daftar 16 fitur morfologi numerik standar
FEATURE_COLUMNS: list[str] = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRatio",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "Roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]

# Kelompok fitur untuk analisis domain morfologi
SIZE_DIMENSION_FEATURES: list[str] = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "ConvexArea",
    "EquivDiameter",
]

SHAPE_FORM_FEATURES: list[str] = [
    "AspectRatio",
    "Eccentricity",
    "Extent",
    "Solidity",
    "Roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]

# Kolom label referensi (HANYA untuk validasi eksternal post-hoc, BUKAN fitur training)
TARGET_COLUMN: str = "Class"

# Daftar metode linkage yang dibandingkan pada Agglomerative Hierarchical Clustering
LINKAGE_METHODS: list[str] = ["ward", "complete", "average", "single"]

# Metrik jarak yang diuji pada tuning hiperparameter
# Catatan matematis: 'ward' hanya valid dengan jarak 'euclidean'
DISTANCE_METRICS_BY_LINKAGE: dict[str, list[str]] = {
    "ward": ["euclidean"],
    "complete": ["euclidean", "manhattan", "cosine"],
    "average": ["euclidean", "manhattan", "cosine"],
    "single": ["euclidean", "manhattan", "cosine"],
}

# Rentang kandidat jumlah klaster k untuk penyetelan hiperparameter
K_RANGE: list[int] = list(range(2, 11))  # k = 2 s.d. 10


def ensure_output_dirs() -> None:
    """Memastikan seluruh folder luaran tersedia sebelum menyimpan grafik/tabel/model."""
    for folder in (DATA_DIR, OUTPUTS_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
