from pathlib import Path
import torch
import pandas as pd
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# =========================================================
# CONFIG
# =========================================================

YOLO_MODEL_PATH = (
    r"G:\LungCancerDetection\yolov5\runs\train\exp4\weights\best.pt"
)

EVAL_ROOT = Path(
    r"G:\LungCancerDetection\evaluation"
)

NO_NODULE_DIR = EVAL_ROOT / "no_nodule"
NODULE_DIR = EVAL_ROOT / "nodule"

CONF_THRESHOLD = 0.20

# =========================================================
# OUTPUTS
# =========================================================

RESULTS_CSV = EVAL_ROOT / "yolo_predictions.csv"

METRICS_TXT = EVAL_ROOT / "yolo_metrics.txt"

CONF_MATRIX_PNG = (
    EVAL_ROOT /
    "yolo_nodule_vs_no_nodule_confusion_matrix.png"
)

# =========================================================
# LOAD YOLO MODEL
# =========================================================

print("Loading YOLO model...")

model = torch.hub.load(
    'ultralytics/yolov5',
    'custom',
    path=YOLO_MODEL_PATH,
    force_reload=False
)

model.conf = CONF_THRESHOLD

print("Model loaded successfully.")

# =========================================================
# COLLECT IMAGES
# =========================================================

EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff"
}

samples = []

for img_path in NO_NODULE_DIR.iterdir():

    if img_path.suffix.lower() in EXTENSIONS:

        samples.append(
            (
                str(img_path),
                0       # no nodule
            )
        )

for img_path in NODULE_DIR.iterdir():

    if img_path.suffix.lower() in EXTENSIONS:

        samples.append(
            (
                str(img_path),
                1       # nodule
            )
        )

print(f"\nTotal evaluation images: {len(samples)}")

# =========================================================
# INFERENCE
# =========================================================

y_true = []
y_pred = []

records = []

print("\nRunning inference...\n")

for idx, (img_path, gt_label) in enumerate(samples):

    results = model(img_path)

    detections = results.xyxy[0]

    pred_label = 1 if len(detections) > 0 else 0

    y_true.append(gt_label)
    y_pred.append(pred_label)

    records.append(
        {
            "image": Path(img_path).name,
            "ground_truth":
                "nodule"
                if gt_label == 1
                else "no_nodule",

            "prediction":
                "nodule"
                if pred_label == 1
                else "no_nodule"
        }
    )

    if (idx + 1) % 25 == 0:

        print(
            f"Processed "
            f"{idx + 1}/{len(samples)}"
        )

# =========================================================
# SAVE PREDICTIONS
# =========================================================

df = pd.DataFrame(records)

df.to_csv(
    RESULTS_CSV,
    index=False
)

# =========================================================
# METRICS
# =========================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(
    y_true,
    y_pred
)

tn, fp, fn, tp = cm.ravel()

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0
)

report = classification_report(
    y_true,
    y_pred,
    target_names=[
        "No Nodule",
        "Nodule"
    ]
)

# =========================================================
# SAVE METRICS
# =========================================================

with open(METRICS_TXT, "w") as f:

    f.write(
        "YOLOv5 (Nodule vs No Nodule)\n"
    )

    f.write(
        "=" * 50 + "\n\n"
    )

    f.write(
        f"Accuracy    : {accuracy:.4f}\n"
    )

    f.write(
        f"Precision   : {precision:.4f}\n"
    )

    f.write(
        f"Recall      : {recall:.4f}\n"
    )

    f.write(
        f"F1 Score    : {f1:.4f}\n"
    )

    f.write(
        f"Specificity : {specificity:.4f}\n"
    )

    f.write("\n")

    f.write(report)

# =========================================================
# CONFUSION MATRIX
# =========================================================

light_cmap = LinearSegmentedColormap.from_list(
    "light_yellow",
    [
        "#FFFFFF",
        "#FFF9D6",
        "#FFF2A8",
        "#FFE97A"
    ]
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap=light_cmap,
    cbar=True,
    xticklabels=[
        "No Nodule",
        "Nodule"
    ],
    yticklabels=[
        "No Nodule",
        "Nodule"
    ]
)

plt.title(
    "YOLOv5 (Nodule vs No Nodule)",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel(
    "Predicted Label",
    fontsize=12
)

plt.ylabel(
    "True Label",
    fontsize=12
)

plt.tight_layout()

plt.savefig(
    CONF_MATRIX_PNG,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =========================================================
# PRINT RESULTS
# =========================================================

print("\n" + "=" * 60)
print("YOLOv5 (NODULE VS NO NODULE)")
print("=" * 60)

print(f"\nAccuracy    : {accuracy:.4f}")
print(f"Precision   : {precision:.4f}")
print(f"Recall      : {recall:.4f}")
print(f"F1 Score    : {f1:.4f}")
print(f"Specificity : {specificity:.4f}")

print("\nConfusion Matrix")
print(cm)

print("\nClassification Report")
print(report)

print("\nSaved files:")
print(RESULTS_CSV)
print(METRICS_TXT)
print(CONF_MATRIX_PNG)

print("\nEvaluation complete.")