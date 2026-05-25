from pathlib import Path
import time
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import (
    DataLoader,
    Subset
)

from torchvision import datasets
from torchvision import transforms
from torchvision import models

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from sklearn.model_selection import train_test_split

from multiprocessing import freeze_support

# =========================================================
# REPRODUCIBILITY
# =========================================================

SEED = 42

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

np.random.seed(SEED)
random.seed(SEED)

# =========================================================
# CONFIG
# =========================================================

DATASET_DIR = Path("./classification_dataset")

CHECKPOINT_DIR = Path("./checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

FINAL_MODEL_DIR = Path("./trained_models")
FINAL_MODEL_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 16

MAX_EPOCHS = 50

LEARNING_RATE = 1e-4

PATIENCE = 7

IMAGE_SIZE = 224

NUM_WORKERS = 4

RESUME_TRAINING = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =========================================================
# TRANSFORMS
# =========================================================

train_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.Grayscale(num_output_channels=3),

    transforms.RandomHorizontalFlip(),

    transforms.RandomVerticalFlip(),

    transforms.RandomRotation(15),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.05, 0.05),
        scale=(0.95, 1.05)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.Grayscale(num_output_channels=3),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================================================
# MAIN
# =========================================================

def main():

    print(f"\nUsing device: {DEVICE}")

    # =====================================================
    # DATASET
    # =====================================================

    train_dataset_full = datasets.ImageFolder(
        root=str(DATASET_DIR),
        transform=train_transform
    )

    val_dataset_full = datasets.ImageFolder(
        root=str(DATASET_DIR),
        transform=val_transform
    )

    print("\nClasses:")
    print(train_dataset_full.classes)

    print(f"\nTotal images: {len(train_dataset_full)}")

    # =====================================================
    # TRAIN / VALIDATION SPLIT
    # =====================================================

    indices = list(range(len(train_dataset_full)))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=SEED,
        shuffle=True,
        stratify=train_dataset_full.targets
    )

    train_dataset = Subset(
        train_dataset_full,
        train_indices
    )

    val_dataset = Subset(
        val_dataset_full,
        val_indices
    )

    # =====================================================
    # DATALOADERS
    # =====================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    print(f"\nTrain samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # =====================================================
    # MODEL
    # =====================================================

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier
    model.fc = nn.Sequential(

        nn.Dropout(0.3),

        nn.Linear(
            model.fc.in_features,
            2
        )
    )

    # Unfreeze final layer
    for param in model.fc.parameters():
        param.requires_grad = True

    model = model.to(DEVICE)

    # =====================================================
    # LOSS + OPTIMIZER
    # =====================================================

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.fc.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=3
    )

    # =====================================================
    # RESUME TRAINING
    # =====================================================

    start_epoch = 0

    best_accuracy = 0.0

    epochs_without_improvement = 0

    train_losses = []

    val_accuracies = []

    checkpoint_files = sorted(
        CHECKPOINT_DIR.glob("epoch_*.pth"),
        key=lambda x: int(x.stem.split("_")[1])
    )

    if RESUME_TRAINING and len(checkpoint_files) > 0:

        latest_checkpoint = checkpoint_files[-1]

        print(
            f"\nLoading checkpoint:"
            f"\n{latest_checkpoint}"
        )

        checkpoint = torch.load(
            latest_checkpoint,
            map_location=DEVICE
        )

        # =============================================
        # LOAD MODEL
        # =============================================

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        # =============================================
        # LOAD OPTIMIZER
        # =============================================

        if "optimizer_state_dict" in checkpoint:

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        # =============================================
        # LOAD SCHEDULER
        # =============================================

        if "scheduler_state_dict" in checkpoint:

            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        else:

            print(
                "\nWARNING:"
                "\nNo scheduler state found."
                "\nScheduler starting fresh."
            )

        # =============================================
        # LOAD TRAINING STATE
        # =============================================

        start_epoch = checkpoint.get(
            "epoch",
            0
        )

        best_accuracy = checkpoint.get(
            "best_accuracy",
            checkpoint.get(
                "accuracy",
                0.0
            )
        )

        epochs_without_improvement = checkpoint.get(
            "epochs_without_improvement",
            0
        )

        train_losses = checkpoint.get(
            "train_losses",
            []
        )

        val_accuracies = checkpoint.get(
            "val_accuracies",
            []
        )

        print(
            f"\nResuming training "
            f"from epoch {start_epoch}"
        )

        print(
            f"Best accuracy so far: "
            f"{best_accuracy:.4f}"
        )

    else:

        print(
            "\nNo checkpoint found."
            "\nStarting fresh training."
        )

    # =====================================================
    # TRAINING
    # =====================================================

    start_time = time.time()

    print("\n===== TRAINING STARTED =====")

    for epoch in range(start_epoch, MAX_EPOCHS):

        epoch_start = time.time()

        print(
            f"\n===== "
            f"Epoch {epoch+1}/{MAX_EPOCHS} "
            f"====="
        )

        # =================================================
        # TRAIN
        # =================================================

        model.train()

        running_loss = 0.0

        for batch_idx, (images, labels) in enumerate(train_loader):

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 20 == 0:

                print(
                    f"Batch "
                    f"{batch_idx}/{len(train_loader)} "
                    f"Loss: {loss.item():.4f}"
                )

        epoch_loss = running_loss / len(train_loader)

        train_losses.append(epoch_loss)

        print(f"\nTrain Loss: {epoch_loss:.4f}")

        # =================================================
        # VALIDATION
        # =================================================

        model.eval()

        correct = 0
        total = 0

        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(
                    DEVICE,
                    non_blocking=True
                )

                labels = labels.to(
                    DEVICE,
                    non_blocking=True
                )

                outputs = model(images)

                probs = torch.softmax(
                    outputs,
                    dim=1
                )

                _, preds = torch.max(outputs, 1)

                correct += (
                    preds == labels
                ).sum().item()

                total += labels.size(0)

                all_preds.extend(
                    preds.cpu().numpy()
                )

                all_labels.extend(
                    labels.cpu().numpy()
                )

                all_probs.extend(
                    probs[:, 1].cpu().numpy()
                )

        accuracy = correct / total

        val_accuracies.append(accuracy)

        print(
            f"Validation Accuracy: "
            f"{accuracy:.4f}"
        )

        scheduler.step(accuracy)

        # =================================================
        # SAVE CHECKPOINT
        # =================================================

        checkpoint_data = {

            "epoch": epoch + 1,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "best_accuracy":
                best_accuracy,

            "epochs_without_improvement":
                epochs_without_improvement,

            "train_losses":
                train_losses,

            "val_accuracies":
                val_accuracies,

            "accuracy":
                accuracy,

            "loss":
                epoch_loss
        }

        latest_checkpoint_path = (
            CHECKPOINT_DIR /
            "latest_checkpoint.pth"
        )

        torch.save(
            checkpoint_data,
            latest_checkpoint_path
        )

        epoch_checkpoint_path = (
            CHECKPOINT_DIR /
            f"epoch_{epoch+1}.pth"
        )

        torch.save(
            checkpoint_data,
            epoch_checkpoint_path
        )

        print(
            f"Saved checkpoint:"
            f"\n{epoch_checkpoint_path}"
        )

        # =================================================
        # BEST MODEL
        # =================================================

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            epochs_without_improvement = 0

            best_model_path = (
                CHECKPOINT_DIR /
                "best_model.pth"
            )

            torch.save(
                checkpoint_data,
                best_model_path
            )

            print(
                f"New BEST model saved "
                f"(Acc: {accuracy:.4f})"
            )

        else:

            epochs_without_improvement += 1

            print(
                f"No improvement for "
                f"{epochs_without_improvement} epochs"
            )

        # =================================================
        # EARLY STOPPING
        # =================================================

        if epochs_without_improvement >= PATIENCE:

            print(
                "\nEarly stopping triggered."
            )

            break

        epoch_time = (
            time.time() - epoch_start
        )

        print(
            f"Epoch runtime: "
            f"{epoch_time/60:.2f} minutes"
        )

    # =====================================================
    # FINAL METRICS
    # =====================================================

    print("\n===== FINAL EVALUATION =====")

    print("\nClassification Report:\n")

    print(classification_report(
        all_labels,
        all_preds,
        target_names=train_dataset_full.classes
    ))

    print("\nConfusion Matrix:\n")

    print(confusion_matrix(
        all_labels,
        all_preds
    ))

    try:

        auc = roc_auc_score(
            all_labels,
            all_probs
        )

        print(f"\nROC-AUC: {auc:.4f}")

    except Exception as e:

        print(f"\nROC-AUC failed: {e}")

    # =====================================================
    # SAVE FINAL MODEL
    # =====================================================

    final_model_path = (
        FINAL_MODEL_DIR /
        "lung_nodule_classifier_final.pth"
    )

    torch.save(
        model.state_dict(),
        final_model_path
    )

    print(
        f"\nFinal model saved to:"
        f"\n{final_model_path}"
    )

    print(
        f"\nBest validation accuracy:"
        f" {best_accuracy:.4f}"
    )

    total_runtime = (
        time.time() - start_time
    )

    print(
        f"\nTotal runtime:"
        f" {total_runtime/60:.2f} minutes"
    )

    # =====================================================
    # TRAINING CURVES
    # =====================================================

    plt.figure(figsize=(10, 5))

    plt.plot(train_losses)

    plt.title("Training Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.grid(True)

    plt.show()

    plt.figure(figsize=(10, 5))

    plt.plot(val_accuracies)

    plt.title("Validation Accuracy")

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.grid(True)

    plt.show()


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    freeze_support()

    main()