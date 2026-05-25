from pathlib import Path
import cv2
import random

IMAGE_DIR = Path("./processed_dataset/images")
LABEL_DIR = Path("./processed_dataset/labels")

images = list(IMAGE_DIR.glob("*.png"))

random.shuffle(images)

for image_path in images[:20]:

    image = cv2.imread(str(image_path))

    h, w, _ = image.shape

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    with open(label_path) as f:
        line = f.readline().strip()

    cls, xc, yc, bw, bh = map(float, line.split())

    x1 = int((xc - bw / 2) * w)
    y1 = int((yc - bh / 2) * h)

    x2 = int((xc + bw / 2) * w)
    y2 = int((yc + bh / 2) * h)

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Label Check", image)

    key = cv2.waitKey(0)

    if key == 27:
        break

cv2.destroyAllWindows()