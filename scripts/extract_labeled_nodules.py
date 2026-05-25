import numpy as np

np.int = int

from pathlib import Path
import pylidc as pl
from pylidc.utils import consensus
import cv2

OUTPUT_DIR = Path("./classification_dataset")

BENIGN_DIR = OUTPUT_DIR / "benign"
MALIGNANT_DIR = OUTPUT_DIR / "malignant"

BENIGN_DIR.mkdir(parents=True, exist_ok=True)
MALIGNANT_DIR.mkdir(parents=True, exist_ok=True)

PADDING = 10

benign_count = 0
malignant_count = 0

scans = pl.query(pl.Scan)

print(f"Total scans: {scans.count()}")

for scan_idx, scan in enumerate(scans):

    print(f"\n===== Processing {scan.patient_id} =====")

    try:
        nodules = scan.cluster_annotations()

        print(f"Found {len(nodules)} nodules")

    except Exception as e:

        print(f"Cluster error: {e}")
        continue

    try:
        volume = scan.to_volume()

        print(f"Volume shape: {volume.shape}")

    except Exception as e:

        print(f"Volume error: {e}")
        continue

    for nodule_idx, annotations in enumerate(nodules):

        print(f"\nNodule {nodule_idx}")

        malignancies = [
            ann.malignancy
            for ann in annotations
            if ann.malignancy is not None
        ]

        print(f"Malignancies: {malignancies}")

        if len(malignancies) == 0:

            print("No malignancy scores")
            continue

        avg_malignancy = np.mean(malignancies)

        print(f"Average malignancy: {avg_malignancy}")

        if 2.8 <= avg_malignancy <= 3.2:

            print("Skipping ambiguous")

            continue

        label = (
            "benign"
            if avg_malignancy < 2.8
            else "malignant"
        )

        print(f"Assigned label: {label}")

        try:

            mask, bbox, masks = consensus(
                annotations,
                clevel=0.5
            )

            print(f"BBox: {bbox}")

        except Exception as e:

            print(f"Consensus error: {e}")
            continue

        try:

            z_min = bbox[2].start
            z_max = bbox[2].stop

            z_center = (z_min + z_max) // 2

            print(f"Z center: {z_center}")

            slice_img = volume[
                bbox[0],
                bbox[1],
                z_center
            ]

            print(f"Slice shape: {slice_img.shape}")

        except Exception as e:

            print(f"Slice extraction error: {e}")
            continue

        try:

            slice_img = slice_img.astype(np.float32)

            slice_img -= slice_img.min()

            if slice_img.max() > 0:
                slice_img /= slice_img.max()

            slice_img *= 255

            slice_img = slice_img.astype(np.uint8)

        except Exception as e:

            print(f"Normalization error: {e}")
            continue

        try:

            x_min = 0
            x_max = slice_img.shape[0]

            y_min = 0
            y_max = slice_img.shape[1]

            crop = slice_img[
                x_min:x_max,
                y_min:y_max
            ]

            print(f"Crop shape: {crop.shape}")

            if crop.size == 0:

                print("Empty crop")
                continue

        except Exception as e:

            print(f"Crop error: {e}")
            continue

        filename = (
            f"{scan.patient_id}_"
            f"nodule_{nodule_idx}.png"
        )

        try:

            if label == "benign":

                output_path = BENIGN_DIR / filename

                benign_count += 1

            else:

                output_path = MALIGNANT_DIR / filename

                malignant_count += 1

            success = cv2.imwrite(
                str(output_path),
                crop
            )

            print(f"Save success: {success}")

            print(f"Saved to: {output_path}")

        except Exception as e:

            print(f"Save error: {e}")

print("\n===== DONE =====")

print(f"Benign crops: {benign_count}")
print(f"Malignant crops: {malignant_count}")