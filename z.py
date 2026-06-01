import torch
import cv2
from pathlib import Path

# ==========================================================
# CONFIG
# ==========================================================

MODEL_PATH = (
    r"G:\LungCancerDetection\yolov5\runs\train\exp4\weights\best.pt"
)

INPUT_ROOT = Path(
    r"G:\LungCancerDetection\unified_dataset"
)

OUTPUT_ROOT = Path(
    r"G:\LungCancerDetection\unified_cropped"
)

PROGRESS_FILE = (
    OUTPUT_ROOT /
    "processed_images.txt"
)

CLASSES = [
    "benign",
    "malignant"
]

CONF_THRESHOLD = 0.25

# ==========================================================
# OUTPUT FOLDERS
# ==========================================================

for cls in CLASSES:

    (OUTPUT_ROOT / cls).mkdir(
        parents=True,
        exist_ok=True
    )

# ==========================================================
# LOAD PROGRESS
# ==========================================================

processed = set()

if PROGRESS_FILE.exists():

    with open(
        PROGRESS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        processed = {
            line.strip()
            for line in f
            if line.strip()
        }

print(
    f"Already processed: "
    f"{len(processed)} images"
)

# ==========================================================
# LOAD MODEL
# ==========================================================

print("Loading YOLO model...")

model = torch.hub.load(
    r"G:\LungCancerDetection\yolov5",
    "custom",
    path=MODEL_PATH,
    source="local"
)

model.conf = CONF_THRESHOLD

print("Model loaded")

# ==========================================================
# PROCESS
# ==========================================================

total_images = 0
crops_saved = 0
no_detection = 0

try:

    for cls in CLASSES:

        input_dir = (
            INPUT_ROOT /
            cls
        )

        output_dir = (
            OUTPUT_ROOT /
            cls
        )

        image_files = []

        for ext in (
            "*.png",
            "*.jpg",
            "*.jpeg",
            "*.bmp",
            "*.tif",
            "*.tiff"
        ):

            image_files.extend(
                input_dir.glob(ext)
            )

        print(
            f"\n{cls}: "
            f"{len(image_files)} images"
        )

        for image_path in image_files:

            image_id = str(
                image_path.resolve()
            )

            if image_id in processed:

                continue

            total_images += 1

            image = cv2.imread(
                str(image_path)
            )

            if image is None:

                continue

            results = model(image)

            detections = (
                results.xyxy[0]
                .cpu()
                .numpy()
            )

            if len(detections) == 0:

                no_detection += 1

                with open(
                    PROGRESS_FILE,
                    "a",
                    encoding="utf-8"
                ) as f:

                    f.write(
                        image_id + "\n"
                    )

                processed.add(
                    image_id
                )

                continue

            crop_index = 0

            for det in detections:

                x1, y1, x2, y2 = det[:4]

                x1 = max(
                    0,
                    int(x1)
                )

                y1 = max(
                    0,
                    int(y1)
                )

                x2 = min(
                    image.shape[1],
                    int(x2)
                )

                y2 = min(
                    image.shape[0],
                    int(y2)
                )

                crop = image[
                    y1:y2,
                    x1:x2
                ]

                if crop.size == 0:

                    continue

                output_name = (
                    f"{image_path.stem}"
                    f"_crop{crop_index}"
                    f"{image_path.suffix}"
                )

                output_path = (
                    output_dir /
                    output_name
                )

                cv2.imwrite(
                    str(output_path),
                    crop
                )

                crop_index += 1
                crops_saved += 1

            with open(
                PROGRESS_FILE,
                "a",
                encoding="utf-8"
            ) as f:

                f.write(
                    image_id + "\n"
                )

            processed.add(
                image_id
            )

            if total_images % 100 == 0:

                print(
                    f"Processed "
                    f"{total_images} images | "
                    f"Crops: {crops_saved}"
                )

except KeyboardInterrupt:

    print(
        "\nInterrupted."
    )

# ==========================================================
# SUMMARY
# ==========================================================

print("\n===================")

print(
    f"Images processed: "
    f"{total_images}"
)

print(
    f"Crops saved: "
    f"{crops_saved}"
)

print(
    f"No detections: "
    f"{no_detection}"
)

print(
    f"Progress file: "
    f"{PROGRESS_FILE}"
)

print("\nDONE")