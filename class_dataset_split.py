from pathlib import Path
import random
import shutil

# =========================================================
# CONFIG
# =========================================================

SEED = 42

random.seed(SEED)

INPUT_DATASET = Path(
    r"G:\LungCancerDetection\classification_dataset"
)

OUTPUT_DATASET = Path(
    r"G:\LungCancerDetection\classification_dataset_split"
)

# =========================================================
# CLASS PATHS
# =========================================================

benign_path = INPUT_DATASET / "benign"
malignant_path = INPUT_DATASET / "malignant"

# =========================================================
# OUTPUT SPLITS
# =========================================================

splits = [
    "train",
    "val",
    "internal_test",
    "external_test"
]

classes = [
    "benign",
    "malignant"
]

# =========================================================
# CREATE OUTPUT DIRECTORIES
# =========================================================

for split in splits:

    for cls in classes:

        folder = OUTPUT_DATASET / split / cls

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

# =========================================================
# LOAD FILES
# =========================================================

benign_files = list(benign_path.glob("*"))
malignant_files = list(malignant_path.glob("*"))

print(f"Original benign images: {len(benign_files)}")
print(f"Original malignant images: {len(malignant_files)}")

# =========================================================
# BALANCE DATASET
# =========================================================

min_count = min(
    len(benign_files),
    len(malignant_files)
)

print(f"\nUsing balanced count: {min_count}")

random.shuffle(benign_files)
random.shuffle(malignant_files)

benign_files = benign_files[:min_count]
malignant_files = malignant_files[:min_count]

# =========================================================
# SPLIT COUNTS
# =========================================================

train_count = int(0.70 * min_count)
val_count = int(0.10 * min_count)
internal_test_count = int(0.15 * min_count)

# Remaining goes to external test
external_test_count = (
    min_count
    - train_count
    - val_count
    - internal_test_count
)

print("\nSplit counts per class:")
print(f"Train: {train_count}")
print(f"Validation: {val_count}")
print(f"Internal Test: {internal_test_count}")
print(f"External Test: {external_test_count}")

# =========================================================
# SPLIT FUNCTION
# =========================================================

def split_files(file_list):

    train = file_list[:train_count]

    val = file_list[
        train_count:
        train_count + val_count
    ]

    internal_test = file_list[
        train_count + val_count:
        train_count + val_count + internal_test_count
    ]

    external_test = file_list[
        train_count + val_count + internal_test_count:
    ]

    return {
        "train": train,
        "val": val,
        "internal_test": internal_test,
        "external_test": external_test
    }

# =========================================================
# CREATE SPLITS
# =========================================================

benign_split = split_files(benign_files)
malignant_split = split_files(malignant_files)

# =========================================================
# COPY FILES
# =========================================================

def copy_files(split_dict, class_name):

    for split_name, files in split_dict.items():

        output_folder = (
            OUTPUT_DATASET
            / split_name
            / class_name
        )

        for file_path in files:

            shutil.copy2(
                file_path,
                output_folder / file_path.name
            )

# =========================================================
# COPY BENIGN
# =========================================================

copy_files(
    benign_split,
    "benign"
)

# =========================================================
# COPY MALIGNANT
# =========================================================

copy_files(
    malignant_split,
    "malignant"
)

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n===== DATASET SPLIT COMPLETE =====")

for split in splits:

    benign_count = len(
        list(
            (OUTPUT_DATASET / split / "benign").glob("*")
        )
    )

    malignant_count = len(
        list(
            (OUTPUT_DATASET / split / "malignant").glob("*")
        )
    )

    print(f"\n{split.upper()}")

    print(f"Benign: {benign_count}")

    print(f"Malignant: {malignant_count}")

    print(f"Total: {benign_count + malignant_count}")