# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torchvision import models
# from collections import Counter

# from process import get_loaders

# # =============================
# # CONFIG
# # =============================
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# EPOCHS = 10
# LR = 5e-5
# LAMBDA_PROTO = 0.1

# # =============================
# # LOAD DATA
# # =============================
# train_loader, val_loader, test_loader = get_loaders()

# # =============================
# # CLASS WEIGHTS (your counts)
# # =============================
# class_counts = {0:195, 1:115, 2:155, 3:148}
# total = sum(class_counts.values())

# weights = [total / class_counts[i] for i in range(4)]
# weights = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

# print("Class weights:", weights)

# # =============================
# # PAN MODEL
# # =============================
# class PANModel(nn.Module):
#     def __init__(self, num_classes=4, feat_dim=512):
#         super().__init__()

#         backbone = models.resnet18(weights="IMAGENET1K_V1")

#         # Remove FC layer
#         self.encoder = nn.Sequential(*list(backbone.children())[:-1])

#         # Freeze everything first
#         for param in self.encoder.parameters():
#             param.requires_grad = False

#         # Unfreeze deeper layers (IMPORTANT)
#         for param in self.encoder[-1].parameters():  # layer4
#             param.requires_grad = True

#         for param in self.encoder[-2].parameters():  # layer3
#             param.requires_grad = True

#         # Learnable prototypes
#         self.prototypes = nn.Parameter(torch.randn(num_classes, feat_dim))

#     def forward(self, x):
#         feat = self.encoder(x)                 # [B, 512, 1, 1]
#         feat = feat.view(feat.size(0), -1)     # [B, 512]

#         # Normalize (CRITICAL)
#         feat = F.normalize(feat, dim=1)
#         proto = F.normalize(self.prototypes, dim=1)

#         logits = torch.matmul(feat, proto.t())  # cosine similarity

#         return logits, feat

# # =============================
# # PROTOTYPE LOSS
# # =============================
# def prototype_loss(feat, labels, prototypes):
#     target_proto = prototypes[labels]
#     return F.mse_loss(feat, target_proto)

# # =============================
# # INIT MODEL
# # =============================
# model = PANModel().to(DEVICE)

# criterion = nn.CrossEntropyLoss(weight=weights)
# optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# # =============================
# # TRAINING LOOP
# # =============================
# for epoch in range(EPOCHS):
#     print(f"\n===== Epoch {epoch+1} =====")

#     model.train()
#     total_loss = 0

#     for batch_idx, (imgs, labels) in enumerate(train_loader):
#         imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

#         logits, feat = model(imgs)

#         ce_loss = criterion(logits, labels)
#         proto_loss = prototype_loss(feat, labels, model.prototypes)

#         loss = ce_loss + LAMBDA_PROTO * proto_loss

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()

#         # 🔍 Collapse detection
#         if batch_idx % 20 == 0:
#             preds = torch.argmax(logits, dim=1)
#             counts = Counter(preds.cpu().numpy())

#             conf = F.softmax(logits, dim=1).max(dim=1)[0].mean().item()

#             print(f"[Batch {batch_idx}]")
#             print("Pred dist:", counts)
#             print("Confidence:", round(conf, 4))
#             print("-"*30)

#     print(f"Train Loss: {total_loss:.4f}")

#     # =============================
#     # VALIDATION
#     # =============================
#     model.eval()
#     correct = 0
#     total = 0
#     val_preds = []

#     with torch.no_grad():
#         for imgs, labels in val_loader:
#             imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

#             logits, _ = model(imgs)
#             preds = torch.argmax(logits, dim=1)

#             correct += (preds == labels).sum().item()
#             total += labels.size(0)

#             val_preds.extend(preds.cpu().numpy())

#     acc = correct / total
#     print(f"Validation Accuracy: {acc:.4f}")
#     print("Val Pred Distribution:", Counter(val_preds))



import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np

from process import get_loaders

# =============================
# CONFIG
# =============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 20
LR = 5e-5
LAMBDA_PROTO = 0.1

CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# =============================
# LOAD DATA
# =============================
train_loader, val_loader, test_loader = get_loaders()

# =============================
# CLASS WEIGHTS
# =============================
class_counts = {0:195, 1:115, 2:155, 3:148}
total = sum(class_counts.values())
weights = torch.tensor([total / class_counts[i] for i in range(4)], dtype=torch.float32).to(DEVICE)

# =============================
# MODEL
# =============================
class PANModel(nn.Module):
    def __init__(self, num_classes=4, feat_dim=512):
        super().__init__()
        backbone = models.resnet18(weights="IMAGENET1K_V1")
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])

        for param in self.encoder.parameters():
            param.requires_grad = False

        for param in self.encoder[-1].parameters():
            param.requires_grad = True
        for param in self.encoder[-2].parameters():
            param.requires_grad = True

        self.prototypes = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, x):
        feat = self.encoder(x)
        feat = feat.view(feat.size(0), -1)

        feat = F.normalize(feat, dim=1)
        proto = F.normalize(self.prototypes, dim=1)

        logits = torch.matmul(feat, proto.t())
        return logits, feat

# =============================
# LOSS
# =============================
def prototype_loss(feat, labels, prototypes):
    return F.mse_loss(feat, prototypes[labels])

# =============================
# INIT
# =============================
model = PANModel().to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

start_epoch = 0
best_acc = 0

history = {
    "train_loss": [],
    "val_acc": []
}

# =============================
# RESUME (if exists)
# =============================
latest_path = os.path.join(CHECKPOINT_DIR, "latest.pth")

if os.path.exists(latest_path):
    print("Resuming from latest checkpoint...")
    checkpoint = torch.load(latest_path)

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    start_epoch = checkpoint["epoch"] + 1
    best_acc = checkpoint["best_acc"]
    history = checkpoint["history"]

# =============================
# TRAIN
# =============================
for epoch in range(start_epoch, EPOCHS):
    print(f"\n===== Epoch {epoch+1} =====")

    model.train()
    total_loss = 0

    for batch_idx, (imgs, labels) in enumerate(train_loader):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        logits, feat = model(imgs)

        ce = criterion(logits, labels)
        proto = prototype_loss(feat, labels, model.prototypes)
        loss = ce + LAMBDA_PROTO * proto

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # 🔍 collapse detection
        if batch_idx % 20 == 0:
            preds = torch.argmax(logits, dim=1)
            conf = F.softmax(logits, dim=1).max(dim=1)[0].mean().item()

            print(f"[Batch {batch_idx}]")
            print("Pred dist:", Counter(preds.cpu().numpy()))
            print("Confidence:", round(conf, 4))
            print("-"*30)

    avg_loss = total_loss
    history["train_loss"].append(avg_loss)

    # =============================
    # VALIDATION
    # =============================
    model.eval()
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            logits, _ = model(imgs)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = correct / total
    history["val_acc"].append(acc)

    print(f"Train Loss: {avg_loss:.4f}")
    print(f"Validation Accuracy: {acc:.4f}")

    # =============================
    # SAVE CONFUSION MATRIX
    # =============================
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(5,5))
    plt.imshow(cm, interpolation='nearest')
    plt.title(f"Confusion Matrix Epoch {epoch+1}")
    plt.colorbar()
    plt.savefig(os.path.join(CHECKPOINT_DIR, f"cm_epoch_{epoch+1}.png"))
    plt.close()

    # =============================
    # SAVE LATEST
    # =============================
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_acc": best_acc,
        "history": history
    }, latest_path)

    # =============================
    # SAVE BEST
    # =============================
    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "best.pth"))
        print("✔️ Best model updated")

# =============================
# SAVE TRAINING CURVES
# =============================
plt.plot(history["train_loss"], label="Train Loss")
plt.plot(history["val_acc"], label="Val Acc")
plt.legend()
plt.title("Training Curve")
plt.savefig(os.path.join(CHECKPOINT_DIR, "training_curve.png"))
plt.close()

print("\nTraining complete.")