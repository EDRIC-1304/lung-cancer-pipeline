from pathlib import Path
import shutil
import random

# ==========================================================
# CONFIG
# ==========================================================

INPUT_ROOT = Path(
    r"G:\LungCancerDetection\unified_cropped"
)

OUTPUT_ROOT = Path(
    r"G:\LungCancerDetection\dataset_split"
)

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ==========================================================
# SETUP
# ==========================================================

random.seed(RANDOM_SEED)

CLASSES = [
    "benign",
    "malignant"
]

for split in [
    "train",
    "val",
    "test_internal",
    "test_external"
]:

    for cls in CLASSES:

        (
            OUTPUT_ROOT /
            split /
            cls
        ).mkdir(
            parents=True,
            exist_ok=True
        )

# ==========================================================
# LOAD FILES
# ==========================================================

internal = {
    "benign": [],
    "malignant": []
}

external = {
    "benign": [],
    "malignant": []
}

for cls in CLASSES:

    class_dir = (
        INPUT_ROOT /
        cls
    )

    for file_path in class_dir.iterdir():

        if not file_path.is_file():
            continue

        if file_path.name.startswith(
            "IQOTH_"
        ):

            external[cls].append(
                file_path
            )

        else:

            internal[cls].append(
                file_path
            )

# ==========================================================
# BALANCE INTERNAL DATA
# ==========================================================

minority_count = min(
    len(internal["benign"]),
    len(internal["malignant"])
)

print(
    f"Balancing to {minority_count} "
    f"images per class"
)

for cls in CLASSES:

    random.shuffle(
        internal[cls]
    )

    internal[cls] = internal[cls][
        :minority_count
    ]

# ==========================================================
# SPLIT INTERNAL DATA
# ==========================================================

summary = {}

for cls in CLASSES:

    files = internal[cls]

    random.shuffle(files)

    train_count = int(
        len(files) * TRAIN_RATIO
    )

    val_count = int(
        len(files) * VAL_RATIO
    )

    train_files = files[
        :train_count
    ]

    val_files = files[
        train_count:
        train_count + val_count
    ]

    test_files = files[
        train_count + val_count:
    ]

    # ----------------------------
    # TRAIN
    # ----------------------------

    for f in train_files:

        shutil.copy2(

            f,

            OUTPUT_ROOT /
            "train" /
            cls /
            f.name
        )

    # ----------------------------
    # VAL
    # ----------------------------

    for f in val_files:

        shutil.copy2(

            f,

            OUTPUT_ROOT /
            "val" /
            cls /
            f.name
        )

    # ----------------------------
    # TEST INTERNAL
    # ----------------------------

    for f in test_files:

        shutil.copy2(

            f,

            OUTPUT_ROOT /
            "test_internal" /
            cls /
            f.name
        )

    # ----------------------------
    # TEST EXTERNAL
    # ----------------------------

    for f in external[cls]:

        shutil.copy2(

            f,

            OUTPUT_ROOT /
            "test_external" /
            cls /
            f.name
        )

    summary[cls] = {

        "train":
            len(train_files),

        "val":
            len(val_files),

        "test_internal":
            len(test_files),

        "test_external":
            len(external[cls])
    }

# ==========================================================
# SUMMARY
# ==========================================================

print("\n========================")

for cls in CLASSES:

    print(
        f"\n{cls.upper()}"
    )

    print(
        f"Train: "
        f"{summary[cls]['train']}"
    )

    print(
        f"Val: "
        f"{summary[cls]['val']}"
    )

    print(
        f"Internal Test: "
        f"{summary[cls]['test_internal']}"
    )

    print(
        f"External Test: "
        f"{summary[cls]['test_external']}"
    )

print("\nDONE")