# Imports libraries for tables, images, arrays, and PyTorch.
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Picks Apple Silicon GPU (mps) if available, otherwise uses CPU.
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Running U-Net on:", device)

# Resizes MRI scans and binary masks to the same laptop-friendly size.
img_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])
mask_transform = transforms.Compose([
    transforms.Resize((128, 128), interpolation=Image.NEAREST),
    transforms.ToTensor(),
])

# Finds the image and mask path columns inside the split CSV.
def find_path_columns(df):
    img_col = next((c for c in ["image_path", "img_path", "image"] if c in df.columns), None)
    mask_col = next((c for c in ["mask_path", "mask"] if c in df.columns), None)
    return img_col, mask_col

# Loads paired MRI scans and masks (using a blank mask only if a CSV lacks mask paths).
class SegmentationSet(Dataset):
    def __init__(self, csv_file):
        self.rows = pd.read_csv(csv_file)
        self.img_col, self.mask_col = find_path_columns(self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        image = Image.open(row[self.img_col]).convert("RGB")
        if self.mask_col and pd.notna(row[self.mask_col]) and Path(str(row[self.mask_col])).exists():
            mask = Image.open(row[self.mask_col]).convert("L")
            mask_tensor = (mask_transform(mask) > 0.5).float()
        else:
            mask_tensor = torch.zeros((1, 128, 128), dtype=torch.float32)
        return img_transform(image), mask_tensor

# Creates batch loaders for train, validation, and test splits.
train_loader = DataLoader(SegmentationSet("outputs/seg_train_split.csv"), batch_size=8, shuffle=True)
val_loader = DataLoader(SegmentationSet("outputs/seg_val_split.csv"), batch_size=8)
test_loader = DataLoader(SegmentationSet("outputs/seg_test_split.csv"), batch_size=8)

# Reusable two-convolution block used in encoder and decoder.
def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(),
    )

# Compact U-Net with skip connections to preserve tumor boundaries.
class EasyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = conv_block(3, 16)
        self.enc2 = conv_block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = conv_block(32, 16)
        self.out_conv = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)

# Computes Dice score and IoU for predicted binary masks.
def dice_and_iou(preds, targets, eps=1e-6):
    preds = (torch.sigmoid(preds) > 0.5).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = ((preds + targets) > 0).float().sum(dim=(1, 2, 3))
    dice = ((2 * inter + eps) / (preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + eps)).mean().item()
    iou = ((inter + eps) / (union + eps)).mean().item()
    return dice, iou

# Initializes U-Net, BCE loss, and Adam optimizer.
model = EasyUNet().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Trains for 5 epochs and keeps the checkpoint with the best validation Dice score.
Path("saved_models").mkdir(exist_ok=True)
best_dice = -1.0
for epoch in range(1, 6):
    model.train()
    total_loss = 0.0
    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    model.eval()
    val_dices = []
    with torch.no_grad():
        for images, masks in val_loader:
            outputs = model(images.to(device))
            d, _ = dice_and_iou(outputs, masks.to(device))
            val_dices.append(d)

    val_dice = float(np.mean(val_dices)) if val_dices else 0.0
    print(f"Epoch {epoch}/5 | Loss: {total_loss/len(train_loader):.4f} | Val Dice: {val_dice:.4f}")
    if val_dice >= best_dice:
        best_dice = val_dice
        torch.save(model.state_dict(), "saved_models/unet_best.pth")

# Evaluates the best checkpoint on the unseen patient test split.
model.load_state_dict(torch.load("saved_models/unet_best.pth", map_location=device))
model.eval()
test_dices, test_ious = [], []
with torch.no_grad():
    for images, masks in test_loader:
        outputs = model(images.to(device))
        d, i = dice_and_iou(outputs, masks.to(device))
        test_dices.append(d)
        test_ious.append(i)

print(f"\nU-Net Test Dice: {np.mean(test_dices):.4f} | Test IoU: {np.mean(test_ious):.4f}")
