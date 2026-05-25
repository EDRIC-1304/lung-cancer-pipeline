# import os
# import cv2
# import torch
# from torch.utils.data import Dataset, DataLoader
# import torchvision.transforms as transforms

# # =============================
# # CONFIG
# # =============================
# DATA_PATH = "data/processed2"

# BATCH_SIZE = 16

# # =============================
# # TRANSFORMS
# # =============================
# train_transforms = transforms.Compose([
#     transforms.ToPILImage(),

#     transforms.RandomHorizontalFlip(p=0.5),
#     transforms.RandomRotation(10),

#     transforms.ToTensor(),

#     transforms.Normalize(
#         mean=[0.485, 0.456, 0.406],
#         std =[0.229, 0.224, 0.225]
#     )
# ])

# val_transforms = transforms.Compose([
#     transforms.ToPILImage(),

#     transforms.ToTensor(),

#     transforms.Normalize(
#         mean=[0.485, 0.456, 0.406],
#         std =[0.229, 0.224, 0.225]
#     )
# ])

# # =============================
# # DATASET
# # =============================
# class LungDataset(Dataset):
#     def __init__(self, root_dir, transform=None):
#         self.samples = []
#         self.transform = transform

#         class_map = {
#             "adenocarcinoma": 0,
#             "large_cell": 1,
#             "squamous_cell": 2,
#             "normal": 3
#         }

#         for class_name in os.listdir(root_dir):
#             class_path = os.path.join(root_dir, class_name)

#             if not os.path.isdir(class_path):
#                 continue

#             label = class_map[class_name]

#             for file in os.listdir(class_path):
#                 if file.lower().endswith((".png", ".jpg", ".jpeg")):
#                     self.samples.append((os.path.join(class_path, file), label))

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         path, label = self.samples[idx]

#         img = cv2.imread(path)
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#         if self.transform:
#             img = self.transform(img)

#         return img, label


# # =============================
# # LOAD DATA
# # =============================
# train_dataset = LungDataset(os.path.join(DATA_PATH, "train"), transform=train_transforms)
# val_dataset   = LungDataset(os.path.join(DATA_PATH, "valid"), transform=val_transforms)
# test_dataset  = LungDataset(os.path.join(DATA_PATH, "test"),  transform=val_transforms)

# train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
# val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE)
# test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# # =============================
# # SANITY CHECK
# # =============================
# imgs, labels = next(iter(train_loader))

# print("Image batch shape:", imgs.shape)   # should be [B, 3, 224, 224]
# print("Labels:", labels[:8])
# print("Value range:", imgs.min().item(), imgs.max().item())

# from collections import Counter

# all_labels = []

# for _, labels in train_loader:
#     all_labels.extend(labels.tolist())

# print(Counter(all_labels))


import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# =============================
# CONFIG
# =============================
DATA_PATH = "data/processed2"
BATCH_SIZE = 16

# =============================
# TRANSFORMS
# =============================
train_transforms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
])

val_transforms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
])

# =============================
# DATASET
# =============================
class LungDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform

        class_map = {
            "adenocarcinoma": 0,
            "large_cell": 1,
            "squamous_cell": 2,
            "normal": 3
        }

        for class_name in os.listdir(root_dir):
            class_path = os.path.join(root_dir, class_name)

            if not os.path.isdir(class_path):
                continue

            label = class_map[class_name]

            for file in os.listdir(class_path):
                if file.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append((os.path.join(class_path, file), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(img)

        return img, label

# =============================
# GET LOADERS
# =============================
def get_loaders():
    train_dataset = LungDataset(os.path.join(DATA_PATH, "train"), transform=train_transforms)
    val_dataset   = LungDataset(os.path.join(DATA_PATH, "valid"), transform=val_transforms)
    test_dataset  = LungDataset(os.path.join(DATA_PATH, "test"),  transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    return train_loader, val_loader, test_loader