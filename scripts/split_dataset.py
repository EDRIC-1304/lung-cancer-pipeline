from pathlib import Path
import random
import shutil

random.seed(42)

BASE = Path("./processed_dataset")

images = list((BASE / "images").glob("*.png"))

random.shuffle(images)

split_idx = int(len(images) * 0.8)

train_images = images[:split_idx]
val_images = images[split_idx:]

for split_name, split_images in [
    ("train", train_images),
    ("val", val_images)
]:

    image_out = BASE / "images" / split_name
    label_out = BASE / "labels" / split_name

    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    for img_path in split_images:

        label_path = BASE / "labels" / f"{img_path.stem}.txt"

        shutil.move(str(img_path), image_out / img_path.name)
        shutil.move(str(label_path), label_out / label_path.name)

print("Dataset split complete.")