from pathlib import Path
import random
import shutil

# =========================================================
# CONFIG
# =========================================================

SEED = 42
random.seed(SEED)

NORMAL_DIR = Path(
    r"G:\LungCancerDetection\unified_dataset\normal"
)

BENIGN_DIR = Path(
    r"G:\LungCancerDetection\unified_dataset\benign"
)

MALIGNANT_DIR = Path(
    r"G:\LungCancerDetection\unified_dataset\malignant"
)

OUTPUT_ROOT = Path(
    r"G:\LungCancerDetection\evaluation"
)

# =========================================================
# NUMBER OF SAMPLES
# =========================================================
# Change these as needed

NORMAL_SAMPLES = 200

BENIGN_SAMPLES = 100

MALIGNANT_SAMPLES = 100

# =========================================================
# OUTPUT FOLDERS
# =========================================================

NO_NODULE_DIR = OUTPUT_ROOT / "no_nodule"

NODULE_DIR = OUTPUT_ROOT / "nodule"

NO_NODULE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

NODULE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# =========================================================
# IMAGE EXTENSIONS
# =========================================================

EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
}

# =========================================================
# LOAD FILES
# =========================================================

normal_files = [
    f for f in NORMAL_DIR.iterdir()
    if f.suffix.lower() in EXTENSIONS
]

benign_files = [
    f for f in BENIGN_DIR.iterdir()
    if f.suffix.lower() in EXTENSIONS
]

malignant_files = [
    f for f in MALIGNANT_DIR.iterdir()
    if f.suffix.lower() in EXTENSIONS
]

print(f"Normal images found: {len(normal_files)}")
print(f"Benign images found: {len(benign_files)}")
print(f"Malignant images found: {len(malignant_files)}")

# =========================================================
# RANDOM SAMPLE
# =========================================================

normal_selected = random.sample(
    normal_files,
    min(NORMAL_SAMPLES, len(normal_files))
)

benign_selected = random.sample(
    benign_files,
    min(BENIGN_SAMPLES, len(benign_files))
)

malignant_selected = random.sample(
    malignant_files,
    min(MALIGNANT_SAMPLES, len(malignant_files))
)

# =========================================================
# COPY NORMAL
# =========================================================

for idx, file_path in enumerate(normal_selected):

    dst = (
        NO_NODULE_DIR /
        f"normal_{idx:05d}{file_path.suffix}"
    )

    shutil.copy2(file_path, dst)

# =========================================================
# COPY BENIGN
# =========================================================

counter = 0

for file_path in benign_selected:

    dst = (
        NODULE_DIR /
        f"benign_{counter:05d}{file_path.suffix}"
    )

    shutil.copy2(file_path, dst)

    counter += 1

# =========================================================
# COPY MALIGNANT
# =========================================================

for file_path in malignant_selected:

    dst = (
        NODULE_DIR /
        f"malignant_{counter:05d}{file_path.suffix}"
    )

    shutil.copy2(file_path, dst)

    counter += 1

# =========================================================
# SUMMARY
# =========================================================

print("\n===== EVALUATION DATASET CREATED =====")

print(
    f"No Nodule Images : "
    f"{len(list(NO_NODULE_DIR.iterdir()))}"
)

print(
    f"Nodule Images    : "
    f"{len(list(NODULE_DIR.iterdir()))}"
)

print(f"\nSaved to:\n{OUTPUT_ROOT}")