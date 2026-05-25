import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import random
import os

# =============================
# CONFIG
# =============================
DATA_DIR = "processed_dataset"
EPOCHS = 20
BATCH_SIZE = 1
LR = 1e-4
PATCH_SIZE = 96

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================
# DATASET
# =============================
class LungDataset3D(Dataset):
    def __init__(self, data_dir, patch_size=96):
        self.data_dir = data_dir
        self.patch_size = patch_size
        
        self.ids = [f.replace("_img.npy", "") 
                    for f in os.listdir(data_dir) if f.endswith("_img.npy")]

        if len(self.ids) == 0:
            raise ValueError("No data found. Check DATA_DIR path.")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        case_id = self.ids[idx]
        
        img = np.load(os.path.join(self.data_dir, f"{case_id}_img.npy"))
        mask = np.load(os.path.join(self.data_dir, f"{case_id}_mask.npy"))

        D, H, W = img.shape
        ps = self.patch_size

        if D < ps or H < ps or W < ps:
            raise ValueError(f"Scan too small: {img.shape}")

        # Random patch
        z = random.randint(0, D - ps)
        y = random.randint(0, H - ps)
        x = random.randint(0, W - ps)

        img_patch = img[z:z+ps, y:y+ps, x:x+ps]
        mask_patch = mask[z:z+ps, y:y+ps, x:x+ps]

        img_patch = torch.tensor(img_patch).unsqueeze(0)
        mask_patch = torch.tensor(mask_patch).unsqueeze(0)

        return img_patch.float(), mask_patch.float()


# =============================
# MODEL (3D U-NET)
# =============================
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_c, out_c, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_c, out_c, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = DoubleConv(1, 32)
        self.pool1 = nn.MaxPool3d(2)

        self.enc2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool3d(2)

        self.enc3 = DoubleConv(64, 128)

        self.up1 = nn.ConvTranspose3d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose3d(64, 32, 2, stride=2)
        self.dec2 = DoubleConv(64, 32)

        self.out = nn.Conv3d(32, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        d1 = self.up1(e3)
        d1 = self.dec1(torch.cat([d1, e2], dim=1))

        d2 = self.up2(d1)
        d2 = self.dec2(torch.cat([d2, e1], dim=1))

        return torch.sigmoid(self.out(d2))


# =============================
# LOSS
# =============================
def dice_loss(pred, target, smooth=1e-5):
    pred = pred.view(-1)
    target = target.view(-1)

    intersection = (pred * target).sum()
    return 1 - (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def combined_loss(pred, target):
    bce = F.binary_cross_entropy(pred, target)
    d = dice_loss(pred, target)
    return bce + d


def dice_score(pred, target, threshold=0.5, smooth=1e-5):
    pred = (pred > threshold).float()
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


# =============================
# TRAINING
# =============================
dataset = LungDataset3D(DATA_DIR, patch_size=PATCH_SIZE)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = UNet3D().to(device)
optimizer = optim.Adam(model.parameters(), lr=LR)

best_loss = float("inf")

for epoch in range(EPOCHS):
    model.train()
    
    total_loss = 0
    total_dice = 0

    for img, mask in loader:
        img = img.to(device)
        mask = mask.to(device)

        pred = model(img)

        loss = combined_loss(pred, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_dice += dice_score(pred, mask).item()

    avg_loss = total_loss / len(loader)
    avg_dice = total_dice / len(loader)

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Dice: {avg_dice:.4f}")

    # Save best model
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "model_best.pth")