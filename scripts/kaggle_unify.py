from pathlib import Path
import shutil
import re

# ==========================================================
# CONFIG
# ==========================================================

KAGGLE_ROOT = Path(
    r"G:\LungCancerDetection\KaggleDataset1\Lung Cancer Dataset"
)

OUTPUT_ROOT = Path(
    r"G:\LungCancerDetection\unified_dataset"
)

# ==========================================================
# OUTPUT
# ==========================================================

for cls in [
    "normal",
    "benign",
    "malignant"
]:

    (OUTPUT_ROOT / cls).mkdir(
        parents=True,
        exist_ok=True
    )

# ==========================================================
# HELPERS
# ==========================================================

def clean_filename(name):

    name = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        name
    )

    while "__" in name:

        name = name.replace(
            "__",
            "_"
        )

    return name

# ==========================================================
# CLASS MAP
# ==========================================================

CLASS_MAP = {

    "normal": "normal",

    "benign": "benign",

    "malignant": "malignant"
}

# ==========================================================
# COUNTERS
# ==========================================================

normal_count = 0
benign_count = 0
malignant_count = 0

# ==========================================================
# PROCESS
# ==========================================================

for source_folder, label in CLASS_MAP.items():

    source_dir = (
        KAGGLE_ROOT /
        source_folder
    )

    if not source_dir.exists():

        print(
            f"Missing folder: "
            f"{source_dir}"
        )

        continue

    image_files = []

    for ext in (
        "*.png",
        "*.jpg",
        "*.jpeg",
        "*.bmp",
        "*.tif",
        "*.tiff"
    ):

        image_files.extend(
            source_dir.glob(ext)
        )

    print(
        f"\n{source_folder}"
        f" -> {len(image_files)} images"
    )

    for image_path in image_files:

        stem = clean_filename(
            image_path.stem
        )

        new_name = (
            f"KAGGLE_{stem}"
            f"{image_path.suffix.lower()}"
        )

        destination = (
            OUTPUT_ROOT /
            label /
            new_name
        )

        shutil.copy2(
            image_path,
            destination
        )

        if label == "normal":

            normal_count += 1

        elif label == "benign":

            benign_count += 1

        elif label == "malignant":

            malignant_count += 1

# ==========================================================
# SUMMARY
# ==========================================================

print("\n===================")

print(
    f"Normal: {normal_count}"
)

print(
    f"Benign: {benign_count}"
)

print(
    f"Malignant: {malignant_count}"
)

print(
    f"\nTotal: "
    f"{normal_count + benign_count + malignant_count}"
)

print("\nDONE")