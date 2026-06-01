import numpy as np
np.int = int

import shutil
from pathlib import Path

import pylidc as pl

# ==========================================================
# CONFIG
# ==========================================================

LIDC_SLICES_ROOT = Path(
    r"G:\LungCancerDetection\LIDC-IDRI\LIDC-IDRI-slices"
)

OUTPUT_ROOT = Path(
    r"G:\LungCancerDetection\unified_dataset"
)

BENIGN_THRESHOLD = 2.8
MALIGNANT_THRESHOLD = 3.2

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
}

# ==========================================================
# OUTPUT FOLDERS
# ==========================================================

(OUTPUT_ROOT / "benign").mkdir(
    parents=True,
    exist_ok=True
)

(OUTPUT_ROOT / "malignant").mkdir(
    parents=True,
    exist_ok=True
)

# ==========================================================
# COUNTERS
# ==========================================================

patients_processed = 0

benign_nodules = 0
malignant_nodules = 0
uncertain_nodules = 0

benign_images = 0
malignant_images = 0

missing_patients = 0
missing_nodule_folders = 0

# ==========================================================
# GET AVAILABLE PATIENTS
# ==========================================================

patient_folders = {

    p.name: p
    for p in LIDC_SLICES_ROOT.iterdir()
    if p.is_dir()
}

print(
    f"Patients in slice dataset: "
    f"{len(patient_folders)}"
)

# ==========================================================
# PROCESS
# ==========================================================

scans = pl.query(pl.Scan)

for scan_idx, scan in enumerate(scans):

    patient_id = scan.patient_id

    if patient_id not in patient_folders:

        missing_patients += 1
        continue

    patients_processed += 1

    if patients_processed % 25 == 0:

        print(
            f"Processed "
            f"{patients_processed} patients..."
        )

    patient_dir = patient_folders[patient_id]

    try:

        nodules = scan.cluster_annotations()

    except Exception as e:

        print(
            f"Skipping {patient_id}: {e}"
        )

        continue

    # ------------------------------------------------------
    # EACH NODULE
    # ------------------------------------------------------

    for nodule_idx, annotations in enumerate(nodules):

        malignancies = [
            ann.malignancy
            for ann in annotations
        ]

        avg_malignancy = float(
            np.mean(malignancies)
        )

        if avg_malignancy < BENIGN_THRESHOLD:

            label = "benign"
            benign_nodules += 1

        elif avg_malignancy > MALIGNANT_THRESHOLD:

            label = "malignant"
            malignant_nodules += 1

        else:

            uncertain_nodules += 1
            continue

        # --------------------------------------------------
        # MATCH NODULE FOLDER
        # --------------------------------------------------

        nodule_dir = (
            patient_dir /
            f"nodule-{nodule_idx}"
        )

        if not nodule_dir.exists():

            missing_nodule_folders += 1
            continue

        image_dir = (
            nodule_dir /
            "images"
        )

        if not image_dir.exists():

            missing_nodule_folders += 1
            continue

        # --------------------------------------------------
        # FIND IMAGES
        # --------------------------------------------------

        image_files = []

        for file_path in image_dir.iterdir():

            if (
                file_path.is_file()
                and
                file_path.suffix.lower()
                in IMAGE_EXTENSIONS
            ):

                image_files.append(
                    file_path
                )

        # --------------------------------------------------
        # COPY
        # --------------------------------------------------

        for image_path in image_files:

            output_name = (
                f"LIDC_"
                f"{patient_id}_"
                f"nodule_{nodule_idx}_"
                f"{image_path.name}"
            )

            destination = (
                OUTPUT_ROOT /
                label /
                output_name
            )

            shutil.copy2(
                image_path,
                destination
            )

            if label == "benign":

                benign_images += 1

            else:

                malignant_images += 1

# ==========================================================
# SUMMARY
# ==========================================================

print("\n==============================")

print(
    f"Patients processed: "
    f"{patients_processed}"
)

print(
    f"Missing patients: "
    f"{missing_patients}"
)

print()

print(
    f"Benign nodules: "
    f"{benign_nodules}"
)

print(
    f"Malignant nodules: "
    f"{malignant_nodules}"
)

print(
    f"Uncertain nodules: "
    f"{uncertain_nodules}"
)

print()

print(
    f"Benign images copied: "
    f"{benign_images}"
)

print(
    f"Malignant images copied: "
    f"{malignant_images}"
)

print()

print(
    f"Missing nodule folders: "
    f"{missing_nodule_folders}"
)

print(
    f"Total copied: "
    f"{benign_images + malignant_images}"
)

print("\nDONE")