import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

from process import get_loaders

# =============================
# CONFIG
# =============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_PATH = "checkpoints/best.pth"
SAVE_DIR = "test"
os.makedirs(SAVE_DIR, exist_ok=True)

CLASS_NAMES = ["adenocarcinoma", "large_cell", "squamous_cell", "normal"]

# =============================
# MODEL (same as training)
# =============================
class PANModel(nn.Module):
    def __init__(self, num_classes=4, feat_dim=512):
        super().__init__()

        backbone = models.resnet18(weights=None)
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])

        self.prototypes = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, x):
        feat = self.encoder(x)
        feat = feat.view(feat.size(0), -1)

        feat = F.normalize(feat, dim=1)
        proto = F.normalize(self.prototypes, dim=1)

        logits = torch.matmul(feat, proto.t())
        return logits, feat

# =============================
# LOAD MODEL
# =============================
model = PANModel().to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT_PATH))
model.eval()

print("Loaded best model.")

# =============================
# LOAD DATA
# =============================
_, _, test_loader = get_loaders()

# =============================
# TEST LOOP
# =============================
correct = 0
total = 0

all_preds = []
all_labels = []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        logits, _ = model(imgs)
        preds = torch.argmax(logits, dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

accuracy = correct / total
print(f"Test Accuracy: {accuracy:.4f}")

# =============================
# CONFUSION MATRIX
# =============================
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(6,6))
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix (Test)")
plt.colorbar()

tick_marks = np.arange(len(CLASS_NAMES))
plt.xticks(tick_marks, CLASS_NAMES, rotation=45)
plt.yticks(tick_marks, CLASS_NAMES)

plt.xlabel("Predicted")
plt.ylabel("True")

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "confusion_matrix.png"))
plt.close()

# =============================
# CLASSIFICATION REPORT
# =============================
report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES)

with open(os.path.join(SAVE_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

print("\nClassification Report:\n")
print(report)

# =============================
# PREDICTION DISTRIBUTION
# =============================
from collections import Counter

pred_counts = Counter(all_preds)

plt.figure()
plt.bar(pred_counts.keys(), pred_counts.values())
plt.title("Prediction Distribution (Test)")
plt.savefig(os.path.join(SAVE_DIR, "prediction_distribution.png"))
plt.close()

print("\nAll test results saved in /test folder.")