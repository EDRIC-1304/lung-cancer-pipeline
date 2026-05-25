import os
import shutil

SRC_BASE = "data"
DST_BASE = "data/processed"

IMG_EXTENSIONS = (".png", ".jpg", ".jpeg")


def get_class_name(path):
    path = path.lower()
    if "adenocarcinoma" in path:
        return "adenocarcinoma"
    elif "large.cell.carcinoma" in path:
        return "large_cell"
    elif "squamous.cell.carcinoma" in path:
        return "squamous_cell"
    elif "normal" in path:
        return "normal"
    else:
        return None


def create_dirs():
    for split in ["train", "valid", "test"]:
        for cls in ["adenocarcinoma", "large_cell", "squamous_cell", "normal"]:
            path = os.path.join(DST_BASE, split, cls)
            os.makedirs(path, exist_ok=True)


def process_dataset():
    create_dirs()

    for split in ["train", "valid", "test"]:
        print(f"\nProcessing {split}...")

        src_split = os.path.join(SRC_BASE, split)

        counters = {
            "adenocarcinoma": 0,
            "large_cell": 0,
            "squamous_cell": 0,
            "normal": 0
        }

        for root, _, files in os.walk(src_split):
            class_name = get_class_name(root)

            if class_name is None:
                continue

            for file in files:
                if not file.lower().endswith(IMG_EXTENSIONS):
                    continue

                src_path = os.path.join(root, file)

                counters[class_name] += 1
                new_name = f"{class_name}_{split}_{counters[class_name]:04d}.jpg"

                dst_path = os.path.join(
                    DST_BASE,
                    split,
                    class_name,
                    new_name
                )

                shutil.copy2(src_path, dst_path)

        print("Done.")
        print("Counts:", counters)


if __name__ == "__main__":
    process_dataset()