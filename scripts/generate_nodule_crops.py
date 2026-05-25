# SCRIPT 9
from pathlib import Path
import cv2
import numpy as np

RAW_DATASET = Path("./LIDC-IDRI/LIDC-IDRI-slices")

OUTPUT_DIR = Path("./cropped_nodules/unlabeled")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PADDING = 10

for patient_dir in RAW_DATASET.iterdir():

    if not patient_dir.is_dir():
        continue

    patient_id = patient_dir.name

    for nodule_dir in patient_dir.iterdir():

        if not nodule_dir.is_dir():
            continue

        nodule_id = nodule_dir.name

        image_dir = nodule_dir / "images"

        if not image_dir.exists():
            continue

        image_paths = sorted(image_dir.glob("*.png"))

        for image_path in image_paths:

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                continue

            h, w = image.shape

            combined_mask = np.zeros(
                (h, w),
                dtype=np.uint8
            )

            for mask_dir in nodule_dir.glob("mask-*"):

                mask_path = mask_dir / image_path.name

                if not mask_path.exists():
                    continue

                mask = cv2.imread(
                    str(mask_path),
                    cv2.IMREAD_GRAYSCALE
                )

                if mask is None:
                    continue

                combined_mask = cv2.bitwise_or(
                    combined_mask,
                    mask
                )

            if np.count_nonzero(combined_mask) == 0:
                continue

            ys, xs = np.where(combined_mask > 0)

            x_min = max(0, np.min(xs) - PADDING)
            x_max = min(w, np.max(xs) + PADDING)

            y_min = max(0, np.min(ys) - PADDING)
            y_max = min(h, np.max(ys) + PADDING)

            crop = image[y_min:y_max, x_min:x_max]

            if crop.size == 0:
                continue

            output_name = (
                f"{patient_id}_"
                f"{nodule_id}_"
                f"{image_path.stem}.png"
            )

            output_path = OUTPUT_DIR / output_name

            cv2.imwrite(str(output_path), crop)

print("\nFinished generating crops.")