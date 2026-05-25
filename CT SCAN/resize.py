import os
import cv2
from tqdm import tqdm

SRC = "data/processed"
DST = "data/processed2"

IMG_SIZE = 224


def process_and_save():
    for split in ["train", "valid", "test"]:
        for cls in ["adenocarcinoma", "large_cell", "squamous_cell", "normal"]:

            src_path = os.path.join(SRC, split, cls)
            dst_path = os.path.join(DST, split, cls)

            os.makedirs(dst_path, exist_ok=True)

            files = os.listdir(src_path)

            for file in tqdm(files, desc=f"{split}/{cls}"):
                if not file.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue

                src_img_path = os.path.join(src_path, file)
                dst_img_path = os.path.join(dst_path, file)

                img = cv2.imread(src_img_path)

                if img is None:
                    continue

                # Resize ONLY
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

                cv2.imwrite(dst_img_path, img)


if __name__ == "__main__":
    process_and_save()