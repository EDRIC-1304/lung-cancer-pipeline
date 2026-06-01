import os
import copy
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets
from torchvision import transforms
from torchvision import models

from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# ==========================================================
# CONFIG
# ==========================================================

DATASET_ROOT = (
    r"G:\LungCancerDetection\dataset_split"
)

CHECKPOINT_DIR = (
    r"G:\LungCancerDetection\densenet_checkpoints"
)

MODEL_OUTPUT_DIR = (
    r"G:\LungCancerDetection\trained_models"
)

IMAGE_SIZE = 224

BATCH_SIZE = 32

LEARNING_RATE = 1e-4

NUM_EPOCHS = 50

PATIENCE = 15

# ==========================================================
# SETUP
# ==========================================================

os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    f"Using device: {device}"
)

# ==========================================================
# TRANSFORMS
# ==========================================================

train_transform = transforms.Compose([

    transforms.Grayscale(
        num_output_channels=3
    ),

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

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

# ==========================================================
# DATASETS
# ==========================================================

train_dataset = datasets.ImageFolder(
    os.path.join(
        DATASET_ROOT,
        "train"
    ),
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    os.path.join(
        DATASET_ROOT,
        "val"
    ),
    transform=eval_transform
)

test_internal_dataset = datasets.ImageFolder(
    os.path.join(
        DATASET_ROOT,
        "test_internal"
    ),
    transform=eval_transform
)

test_external_dataset = datasets.ImageFolder(
    os.path.join(
        DATASET_ROOT,
        "test_external"
    ),
    transform=eval_transform
)

print(
    "Classes:",
    train_dataset.classes
)

# ==========================================================
# DATALOADERS
# ==========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_internal_loader = DataLoader(
    test_internal_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_external_loader = DataLoader(
    test_external_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================================
# MODEL - DENSENET121
# ==========================================================


model = models.densenet121(
    weights=models.DenseNet121_Weights.DEFAULT
)

num_features = model.classifier.in_features

model.classifier = nn.Linear(
    num_features,
    2
)

model = model.to(device)

# ==========================================================
# LOSS
# ==========================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ==========================================================
# CHECKPOINT
# ==========================================================

checkpoint_path = os.path.join(
    CHECKPOINT_DIR,
    "latest_checkpoint.pth"
)

best_model_path = os.path.join(
    MODEL_OUTPUT_DIR,
    "densenet121_split_classifier_final.pth"
)

start_epoch = 0

best_val_acc = 0

history = []

if os.path.exists(
    checkpoint_path
):

    print(
        "Loading checkpoint..."
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    start_epoch = checkpoint["epoch"] + 1

    best_val_acc = checkpoint[
        "best_val_acc"
    ]

# ==========================================================
# TRAINING
# ==========================================================

best_weights = copy.deepcopy(
    model.state_dict()
)

epochs_without_improvement = 0

for epoch in range(
    start_epoch,
    NUM_EPOCHS
):

    print(
        f"\nEpoch {epoch+1}/{NUM_EPOCHS}"
    )

    # ------------------------------
    # TRAIN
    # ------------------------------

    model.train()

    running_loss = 0

    correct = 0

    total = 0

    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * images.size(0)
        )

        _, preds = torch.max(
            outputs,
            1
        )

        correct += (
            preds == labels
        ).sum().item()

        total += labels.size(0)

    train_loss = (
        running_loss / total
    )

    train_acc = (
        correct / total
    )

    # ------------------------------
    # VALIDATION
    # ------------------------------

    model.eval()

    val_loss = 0

    val_correct = 0

    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            val_loss += (
                loss.item()
                * images.size(0)
            )

            _, preds = torch.max(
                outputs,
                1
            )

            val_correct += (
                preds == labels
            ).sum().item()

            val_total += labels.size(0)

    val_loss /= val_total

    val_acc = (
        val_correct / val_total
    )

    print(
        f"Train Acc: {train_acc:.4f}"
    )

    print(
        f"Val Acc: {val_acc:.4f}"
    )

    history.append({

        "epoch": epoch + 1,

        "train_acc": train_acc,

        "val_acc": val_acc,

        "train_loss": train_loss,

        "val_loss": val_loss
    })

    pd.DataFrame(
        history
    ).to_csv(

        os.path.join(
            CHECKPOINT_DIR,
            "history.csv"
        ),

        index=False
    )

    # ------------------------------
    # BEST MODEL
    # ------------------------------

    if val_acc > best_val_acc:

        best_val_acc = val_acc

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            model.state_dict(),
            best_model_path
        )

        epochs_without_improvement = 0

        print(
            "Saved BEST model"
        )

    else:

        epochs_without_improvement += 1

    # ------------------------------
    # CHECKPOINT
    # ------------------------------

    torch.save({

        "epoch": epoch,

        "model": model.state_dict(),

        "optimizer":
            optimizer.state_dict(),

        "best_val_acc":
            best_val_acc

    }, checkpoint_path)

    # ------------------------------
    # EARLY STOPPING
    # ------------------------------

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            "\nEarly stopping"
        )

        break

# ==========================================================
# LOAD BEST MODEL
# ==========================================================

model.load_state_dict(
    torch.load(
        best_model_path,
        map_location=device
    )
)

# ==========================================================
# EVALUATION FUNCTION
# ==========================================================

def evaluate(
    loader,
    name
):

    model.eval()

    y_true = []

    y_pred = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)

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

    print(
        f"\n{name}"
    )

    print(
        confusion_matrix(
            y_true,
            y_pred
        )
    )

    print(

        classification_report(

            y_true,

            y_pred,

            target_names=[
                "benign",
                "malignant"
            ]
        )
    )

# ==========================================================
# FINAL TESTS
# ==========================================================

evaluate(
    test_internal_loader,
    "INTERNAL TEST"
)

# evaluate(
#     test_external_loader,
#     "EXTERNAL TEST"
# )

print(
    "\nTraining Complete"
)

print(
    f"Best Validation Accuracy: "
    f"{best_val_acc:.4f}"
)