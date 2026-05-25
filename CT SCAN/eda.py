import os
import cv2
import random
import matplotlib.pyplot as plt
from collections import defaultdict

# =============================

# CONFIG
# =============================
BASE_PATH = "data"
SPLITS = ["train", "valid", "test"]
IMG_EXTENSIONS = (".png", ".jpg", ".jpeg")


# =============================
# EXTRACT CLASS NAME CLEANLY
# =============================
def get_class_name(folder_name):
    folder_name = folder_name.lower()

    if "adenocarcinoma" in folder_name:
        return "adenocarcinoma"
    elif "large.cell.carcinoma" in folder_name:
        return "large_cell"
    elif "squamous.cell.carcinoma" in folder_name:
        return "squamous_cell"
    elif "normal" in folder_name:
        return "normal"
    else:
        return "unknown"


# =============================
# COUNT IMAGES (RECURSIVE)
# =============================
def count_images_recursive(folder):
    class_counts = defaultdict(int)
    total = 0

    for root, dirs, files in os.walk(folder):
        class_name = get_class_name(os.path.basename(root))

        for file in files:
            if file.lower().endswith(IMG_EXTENSIONS):
                class_counts[class_name] += 1
                total += 1

    return total, dict(class_counts)


# =============================
# PLOT DISTRIBUTION
# =============================
def plot_distribution(class_counts, title):
    names = list(class_counts.keys())
    values = list(class_counts.values())

    plt.figure()
    plt.bar(names, values)
    plt.title(title)
    plt.xticks(rotation=30)
    plt.show()


# =============================
# IMAGE ANALYSIS
# =============================
def analyze_images(folder):
    sizes = set()
    channels = defaultdict(int)
    corrupted = 0
    total = 0

    for root, _, files in os.walk(folder):
        for file in files:
            if not file.lower().endswith(IMG_EXTENSIONS):
                continue

            path = os.path.join(root, file)
            img = cv2.imread(path)

            total += 1

            if img is None:
                corrupted += 1
                continue

            sizes.add(img.shape)

            if len(img.shape) == 2:
                channels["grayscale"] += 1
            else:
                channels[f"{img.shape[2]}-channel"] += 1

    return sizes, dict(channels), corrupted, total


# =============================
# SHOW SAMPLE IMAGES
# =============================
def show_samples(folder, samples=5):
    class_images = defaultdict(list)

    for root, _, files in os.walk(folder):
        class_name = get_class_name(os.path.basename(root))

        for file in files:
            if file.lower().endswith(IMG_EXTENSIONS):
                class_images[class_name].append(os.path.join(root, file))

    for class_name, images in class_images.items():
        if len(images) == 0:
            continue

        selected = random.sample(images, min(samples, len(images)))

        plt.figure(figsize=(12, 3))
        plt.suptitle(class_name)

        for i, path in enumerate(selected):
            img = cv2.imread(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            plt.subplot(1, samples, i + 1)
            plt.imshow(img)
            plt.axis("off")

        plt.show()


# =============================
# IMBALANCE CHECK
# =============================
def check_imbalance(class_counts):
    values = list(class_counts.values())

    if len(values) == 0:
        return

    max_count = max(values)
    min_count = min(values)

    if min_count == 0:
        print("⚠️ Broken dataset: a class has 0 images")
        return

    ratio = max_count / min_count
    print(f"Imbalance ratio: {ratio:.2f}")

    if ratio > 2:
        print("⚠️ Imbalance detected → model WILL bias")
    else:
        print("✔️ Fairly balanced")


# =============================
# MAIN
# =============================
def run_eda():
    for split in SPLITS:
        path = os.path.join(BASE_PATH, split)

        print(f"\n========== {split.upper()} ==========")

        total, class_counts = count_images_recursive(path)

        print(f"Total images: {total}")
        for cls, cnt in class_counts.items():
            print(f"{cls}: {cnt}")

        check_imbalance(class_counts)

        plot_distribution(class_counts, f"{split} distribution")

        sizes, channels, corrupted, total_imgs = analyze_images(path)

        print("\n--- Image Stats ---")
        print(f"Unique sizes: {len(sizes)}")
        print(f"Example sizes: {list(sizes)[:5]}")
        print(f"Channels: {channels}")
        print(f"Corrupted: {corrupted}/{total_imgs}")

    print("\n========== SAMPLE IMAGES ==========")
    show_samples(os.path.join(BASE_PATH, "train"))


# =============================
# RUN
# =============================
if __name__ == "__main__":
    run_eda()