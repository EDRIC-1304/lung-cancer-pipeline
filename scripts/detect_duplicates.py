from pathlib import Path
from collections import defaultdict
from itertools import combinations

import hashlib
from PIL import Image
import imagehash
from tqdm import tqdm

# ==========================================================
# CONFIG
# ==========================================================

DATASETS = {

    "LIDC":
        Path(
            r"G:\LungCancerDetection\LIDC-IDRI\LIDC-IDRI-slices"
        ),

    "IQOTH":
        Path(
            r"G:\IQ-OTH\dataset"
        ),

    "KAGGLE":
        Path(
            r"G:\KaggleDataset1\Lung Cancer Dataset"
        )
}

IMAGE_EXTENSIONS = {

    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
}

PHASH_THRESHOLD = 3

# ==========================================================
# HELPERS
# ==========================================================

def get_sha256(path):

    sha = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(8192)

            if not chunk:
                break

            sha.update(chunk)

    return sha.hexdigest()


def get_phash(path):

    try:

        img = Image.open(path)

        return imagehash.phash(img)

    except Exception:

        return None


# ==========================================================
# COLLECT IMAGES
# ==========================================================

print("\nCollecting images...")

all_images = []

for dataset_name, dataset_root in DATASETS.items():

    print(f"\nScanning {dataset_name}")

    for file_path in dataset_root.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        # Skip any path containing "mask"
        path_parts = [
            part.lower()
            for part in file_path.parts
        ]

        if any(
            "mask" in part
            for part in path_parts
        ):
            continue

            all_images.append({

                "dataset": dataset_name,

                "path": str(file_path),

                "name": file_path.name
            })

print(
    f"\nTotal images found: "
    f"{len(all_images)}"
)

# ==========================================================
# EXACT DUPLICATES
# ==========================================================

print("\nComputing SHA256 hashes...")

sha_map = defaultdict(list)

for item in tqdm(all_images):

    try:

        sha = get_sha256(item["path"])

        sha_map[sha].append(item)

    except Exception:

        continue

exact_duplicate_groups = []

for sha, items in sha_map.items():

    if len(items) > 1:

        exact_duplicate_groups.append(items)

print(
    f"\nExact duplicate groups: "
    f"{len(exact_duplicate_groups)}"
)

# ==========================================================
# PERCEPTUAL HASHES
# ==========================================================

print("\nComputing pHashes...")

phash_data = []

for item in tqdm(all_images):

    phash = get_phash(item["path"])

    if phash is not None:

        phash_data.append(
            (item, phash)
        )

print(
    f"\nValid pHashes: "
    f"{len(phash_data)}"
)

# ==========================================================
# PERCEPTUAL DUPLICATES
# ==========================================================

print("\nChecking pHash similarity...")

perceptual_duplicates = []

for i in tqdm(range(len(phash_data))):

    item1, hash1 = phash_data[i]

    for j in range(i + 1, len(phash_data)):

        item2, hash2 = phash_data[j]

        distance = hash1 - hash2

        if distance <= PHASH_THRESHOLD:

            perceptual_duplicates.append({

                "distance": distance,

                "item1": item1,

                "item2": item2
            })

print(
    f"\nPerceptual duplicate pairs: "
    f"{len(perceptual_duplicates)}"
)

# ==========================================================
# WRITE EXACT DUPLICATES
# ==========================================================

print("\nWriting exact_duplicates.txt")

with open(
    "exact_duplicates.txt",
    "w",
    encoding="utf-8"
) as f:

    for idx, group in enumerate(
        exact_duplicate_groups,
        start=1
    ):

        f.write(
            f"\n========== "
            f"GROUP {idx} "
            f"==========\n"
        )

        for item in group:

            f.write(
                f"[{item['dataset']}] "
                f"{item['path']}\n"
            )

# ==========================================================
# WRITE PERCEPTUAL DUPLICATES
# ==========================================================

print(
    "\nWriting "
    "perceptual_duplicates.txt"
)

with open(
    "perceptual_duplicates.txt",
    "w",
    encoding="utf-8"
) as f:

    for idx, pair in enumerate(
        perceptual_duplicates,
        start=1
    ):

        f.write(
            f"\n========== "
            f"PAIR {idx} "
            f"==========\n"
        )

        f.write(
            f"Distance: "
            f"{pair['distance']}\n\n"
        )

        f.write(
            f"[{pair['item1']['dataset']}]\n"
            f"{pair['item1']['path']}\n\n"
        )

        f.write(
            f"[{pair['item2']['dataset']}]\n"
            f"{pair['item2']['path']}\n"
        )

# ==========================================================
# SUMMARY
# ==========================================================

print("\n=================================")

print(
    f"Total Images: "
    f"{len(all_images)}"
)

print(
    f"Exact Duplicate Groups: "
    f"{len(exact_duplicate_groups)}"
)

print(
    f"Perceptual Duplicate Pairs: "
    f"{len(perceptual_duplicates)}"
)

print(
    "\nGenerated:"
)

print(
    "exact_duplicates.txt"
)

print(
    "perceptual_duplicates.txt"
)

print("\nDONE")