from pathlib import Path
import cv2
import numpy as np
import shutil

RAW_DATASET = Path("./LIDC-IDRI/LIDC-IDRI-slices")

OUTPUT_IMAGES = Path("./processed_dataset/images")
OUTPUT_LABELS = Path("./processed_dataset/labels")

OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

image_counter = 0

for patient_dir in RAW_DATASET.iterdir():

    if not patient_dir.is_dir():
        continue

    for nodule_dir in patient_dir.iterdir():

        if not nodule_dir.is_dir():
            continue

        image_dir = nodule_dir / "images"

        if not image_dir.exists():
            continue

        image_paths = sorted(image_dir.glob("*.png"))

        for image_path in image_paths:

            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

            if image is None:
                continue

            h, w = image.shape

            combined_mask = np.zeros((h, w), dtype=np.uint8)

            # merge all masks
            for mask_dir in nodule_dir.glob("mask-*"):

                mask_path = mask_dir / image_path.name

                if not mask_path.exists():
                    continue

                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

                if mask is None:
                    continue

                combined_mask = cv2.bitwise_or(combined_mask, mask)

            # skip empty masks
            if np.count_nonzero(combined_mask) == 0:
                continue

            ys, xs = np.where(combined_mask > 0)

            x_min = np.min(xs)
            x_max = np.max(xs)

            y_min = np.min(ys)
            y_max = np.max(ys)

            # YOLO format
            x_center = ((x_min + x_max) / 2) / w
            y_center = ((y_min + y_max) / 2) / h

            box_width = (x_max - x_min) / w
            box_height = (y_max - y_min) / h

            # unique filename
            output_name = f"img_{image_counter:06d}"

            # save image
            output_image_path = OUTPUT_IMAGES / f"{output_name}.png"

            shutil.copy(image_path, output_image_path)

            # save label
            output_label_path = OUTPUT_LABELS / f"{output_name}.txt"

            with open(output_label_path, "w") as f:
                f.write(
                    f"0 {x_center} {y_center} "
                    f"{box_width} {box_height}\n"
                )

            image_counter += 1

print(f"\nGenerated {image_counter} labeled images.")