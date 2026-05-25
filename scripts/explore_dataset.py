from pathlib import Path
import cv2
import numpy as np

DATASET_PATH = Path("./LIDC-IDRI/LIDC-IDRI-slices")

total_patients = 0
total_nodules = 0
total_images = 0
total_masks = 0
empty_masks = 0

for patient_dir in DATASET_PATH.iterdir():

    if not patient_dir.is_dir():
        continue

    total_patients += 1

    for nodule_dir in patient_dir.iterdir():

        if not nodule_dir.is_dir():
            continue

        total_nodules += 1

        image_dir = nodule_dir / "images"

        if image_dir.exists():

            images = list(image_dir.glob("*.png"))
            total_images += len(images)

        # check all mask folders
        for mask_dir in nodule_dir.glob("mask-*"):

            if not mask_dir.is_dir():
                continue

            masks = list(mask_dir.glob("*.png"))

            total_masks += len(masks)

            for mask_path in masks:

                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

                if mask is None:
                    continue

                if np.count_nonzero(mask) == 0:
                    empty_masks += 1

print("\n===== DATASET SUMMARY =====")
print(f"Patients       : {total_patients}")
print(f"Nodules        : {total_nodules}")
print(f"Images         : {total_images}")
print(f"Masks          : {total_masks}")
print(f"Empty Masks    : {empty_masks}")