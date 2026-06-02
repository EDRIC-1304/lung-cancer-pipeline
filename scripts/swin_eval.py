# =========================================================
# SWIN TRANSFORMER EVALUATION SCRIPT
# =========================================================

import os
import numpy as np
import pandas as pd

import torch

from torchvision import datasets
from torchvision import transforms

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.colors import LinearSegmentedColormap

import timm

# =========================================================
# CONFIG
# =========================================================

DATASET_ROOT = (
    r"G:\LungCancerDetection\classification_dataset_split"
)

MODEL_PATH = (
    r"G:\LungCancerDetection\trained_models\swin_transformer_split_classifier_final.pth"
)

EVALUATION_DIR = (
    r"G:\LungCancerDetection\evaluation"
)

IMAGE_SIZE = 224

BATCH_SIZE = 32

# =========================================================
# OUTPUT DIR
# =========================================================

os.makedirs(
    EVALUATION_DIR,
    exist_ok=True
)

# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"Using device: {device}")

# =========================================================
# TRANSFORMS
# =========================================================

eval_transform = transforms.Compose([

    transforms.Grayscale(
        num_output_channels=3
    ),

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================================================
# DATASET
# =========================================================

dataset = datasets.ImageFolder(
    os.path.join(
        DATASET_ROOT,
        "internal_test"
    ),
    transform=eval_transform
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Classes:", dataset.classes)

# =========================================================
# MODEL
# =========================================================

model = timm.create_model(
    "swin_tiny_patch4_window7_224",
    pretrained=False,
    num_classes=2
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model = model.to(device)

model.eval()

print("Model loaded successfully.")

# =========================================================
# INFERENCE
# =========================================================

y_true = []
y_pred = []
y_prob = []

with torch.no_grad():

    for images, labels in loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        probs_malignant = probabilities[:, 1]

        _, preds = torch.max(
            outputs,
            1
        )

        y_true.extend(
            labels.numpy()
        )

        y_pred.extend(
            preds.cpu().numpy()
        )

        y_prob.extend(
            probs_malignant.cpu().numpy()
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
    y_pred
)

recall = recall_score(
    y_true,
    y_pred
)

f1 = f1_score(
    y_true,
    y_pred
)

roc_auc = roc_auc_score(
    y_true,
    y_prob
)

cm = confusion_matrix(
    y_true,
    y_pred
)

tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp)

report = classification_report(
    y_true,
    y_pred,
    target_names=[
        "Benign",
        "Malignant"
    ],
    digits=4
)

# =========================================================
# SAVE SUMMARY CSV
# =========================================================

pd.DataFrame([{

    "Model": "Swin Transformer",

    "Accuracy": accuracy,

    "Precision": precision,

    "Recall": recall,

    "F1 Score": f1,

    "Specificity": specificity,

    "ROC-AUC": roc_auc

}]).to_csv(

    os.path.join(
        EVALUATION_DIR,
        "swin_transformer_summary.csv"
    ),

    index=False
)

# =========================================================
# SAVE REPORT
# =========================================================

with open(

    os.path.join(
        EVALUATION_DIR,
        "swin_transformer_metrics.txt"
    ),

    "w"

) as f:

    f.write(
        "SWIN TRANSFORMER INTERNAL TEST RESULTS\n"
    )

    f.write("=" * 60 + "\n\n")

    f.write(f"Accuracy    : {accuracy:.4f}\n")
    f.write(f"Precision   : {precision:.4f}\n")
    f.write(f"Recall      : {recall:.4f}\n")
    f.write(f"F1 Score    : {f1:.4f}\n")
    f.write(f"Specificity : {specificity:.4f}\n")
    f.write(f"ROC-AUC     : {roc_auc:.4f}\n\n")

    f.write(report)

# =========================================================
# CONFUSION MATRIX
# =========================================================

light_cmap = LinearSegmentedColormap.from_list(
    "light_medical",
    [
        "#FFFFFF",
        "#FFFDE7",
        "#FFF9C4",
        "#FFF59D"
    ]
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap=light_cmap,
    xticklabels=[
        "Benign",
        "Malignant"
    ],
    yticklabels=[
        "Benign",
        "Malignant"
    ]
)

plt.title(
    "Swin Transformer Confusion Matrix"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "Actual Class"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        EVALUATION_DIR,
        "swin_transformer_confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =========================================================
# ROC CURVE
# =========================================================

fpr, tpr, _ = roc_curve(
    y_true,
    y_prob
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"AUC = {roc_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "Swin Transformer ROC Curve"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        EVALUATION_DIR,
        "swin_transformer_roc_curve.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =========================================================
# PREDICTIONS CSV
# =========================================================

pd.DataFrame({

    "Actual": y_true,

    "Predicted": y_pred,

    "Malignant_Probability": y_prob

}).to_csv(

    os.path.join(
        EVALUATION_DIR,
        "swin_transformer_predictions.csv"
    ),

    index=False
)

# =========================================================
# PRINT RESULTS
# =========================================================

print("\n" + "=" * 60)
print("SWIN TRANSFORMER INTERNAL TEST RESULTS")
print("=" * 60)

print(f"Accuracy    : {accuracy:.4f}")
print(f"Precision   : {precision:.4f}")
print(f"Recall      : {recall:.4f}")
print(f"F1 Score    : {f1:.4f}")
print(f"Specificity : {specificity:.4f}")
print(f"ROC-AUC     : {roc_auc:.4f}")

print("\nEvaluation Complete.")