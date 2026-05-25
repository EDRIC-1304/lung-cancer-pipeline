import os
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

# =============================
# PATHS
# =============================
CT_DIR = r"LUNA16 DATASET/subset0/subset0"
ANNOTATION_CSV = r"LUNA16 DATASET/annotations.csv"
PROCESSED_DIR = "processed_dataset"
OUTPUT_CSV = "processed_dataset/labels.csv"

# =============================
# LOAD CT METADATA ONLY
# =============================
def load_ct_metadata(mhd_path):
    img = sitk.ReadImage(mhd_path)
    origin = np.array(img.GetOrigin())      # (x, y, z)
    spacing = np.array(img.GetSpacing())    # (x, y, z)
    return origin, spacing

# =============================
# WORLD → VOXEL → SLICE INDEX
# =============================
def world_to_voxel(world_coord, origin, spacing):
    return np.abs((world_coord - origin) / spacing)

def get_slice_index(z_world, origin, spacing):
    return int((z_world - origin[2]) / spacing[2])

# =============================
# MAIN LABEL GENERATION
# =============================
def generate_labels():
    annotations = pd.read_csv(ANNOTATION_CSV)

    all_labels = []

    scan_folders = os.listdir(PROCESSED_DIR)

    for scan_id in tqdm(scan_folders):
        scan_path = os.path.join(PROCESSED_DIR, scan_id, "slices")

        if not os.path.exists(scan_path):
            continue

        # corresponding CT file
        mhd_path = os.path.join(CT_DIR, scan_id + ".mhd")

        if not os.path.exists(mhd_path):
            print(f"[WARNING] Missing CT for {scan_id}")
            continue

        origin, spacing = load_ct_metadata(mhd_path)

        # get nodules for this scan
        nodules = annotations[annotations["seriesuid"] == scan_id]

        # collect slice indices for nodules
        positive_slices = set()

        for _, row in nodules.iterrows():
            z = row["coordZ"]
            diameter = row["diameter_mm"]

            center_slice = get_slice_index(z, origin, spacing)

            # radius in slices
            radius = int((diameter / spacing[2]) / 2)

            for s in range(center_slice - radius, center_slice + radius + 1):
                positive_slices.add(s)

        # iterate through saved slices
        slice_files = sorted(os.listdir(scan_path))

        for file in slice_files:
            if not file.endswith(".png"):
                continue

            # extract index
            slice_idx = int(file.split("_")[1].split(".")[0])

            label = 1 if slice_idx in positive_slices else 0

            all_labels.append([scan_id, file, label])

    # =============================
    # SAVE CSV
    # =============================
    df = pd.DataFrame(all_labels, columns=["scan_id", "image", "label"])
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n✅ Labels saved to:", OUTPUT_CSV)

    # debug distribution
    print("\nLabel distribution:")
    print(df["label"].value_counts())


# =============================
# RUN
# =============================
if __name__ == "__main__":
    generate_labels()