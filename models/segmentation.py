"""
Virtual Biopsy Project — Stage 4
Tumor Segmentation
Draws exact borders around tumor regions
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ─────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────
PROCESSED_FOLDER = "data/processed/"
OUTPUT_FOLDER    = "models/"
BATCH_SIZE       = 4
EPOCHS           = 20
LEARNING_RATE    = 0.001

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs("data/visualizations/", exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ─────────────────────────────────────────
# STEP 1: Load Data
# ─────────────────────────────────────────
print("\nSTEP 1: Loading data...")

all_slices = []
npz_files  = [f for f in os.listdir(PROCESSED_FOLDER) if f.endswith('.npz')]
print(f"Found {len(npz_files)} processed files")

for fname in npz_files:
    data   = np.load(os.path.join(PROCESSED_FOLDER, fname))
    volume = data['image']
    for slice_2d in volume:
        all_slices.append(slice_2d)

all_slices = np.array(all_slices, dtype=np.float32)
print(f"Total slices loaded: {len(all_slices)}")

# ─────────────────────────────────────────
# STEP 2: Create Segmentation Masks
# Bright pixels = tumor region (label=1)
# Dark pixels   = normal brain (label=0)
# ─────────────────────────────────────────
print("\nSTEP 2: Creating segmentation masks...")

def create_mask(slice_2d):
    # Normalize to 0-1 range
    s_min = slice_2d.min()
    s_max = slice_2d.max()
    if s_max > s_min:
        norm = (slice_2d - s_min) / (s_max - s_min)
    else:
        norm = slice_2d.copy()
    # Pixels brighter than 70% threshold = tumor
    mask = (norm > 0.7).astype(np.float32)
    return mask

all_masks = np.array([create_mask(s) for s in all_slices], dtype=np.float32)
print(f"Masks created: {all_masks.shape}")
print(f"Avg tumor pixels per slice: {all_masks.mean()*100:.1f}%")

# ─────────────────────────────────────────
# STEP 3: Train/Test Split
# ─────────────────────────────────────────
print("\nSTEP 3: Splitting data...")

split      = int(0.8 * len(all_slices))
X_train    = all_slices[:split]
X_test     = all_slices[split:]
y_train    = all_masks[:split]
y_test     = all_masks[split:]

print(f"Training slices: {len(X_train)}")
print(f"Testing slices : {len(X_test)}")

# ─────────────────────────────────────────
# STEP 4: Dataset
# ─────────────────────────────────────────
class SegDataset(Dataset):
    def __init__(self, images, masks):
        self.images = torch.tensor(images).unsqueeze(1)
        self.masks  = torch.tensor(masks).unsqueeze(1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.masks[idx]

train_loader = DataLoader(SegDataset(X_train, y_train),
                          batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(SegDataset(X_test, y_test),
                          batch_size=BATCH_SIZE, shuffle=False)

# ─────────────────────────────────────────
# STEP 5: Build U-Net Model
# U-Net is the best model for segmentation
# It learns to draw borders around tumors
# ─────────────────────────────────────────
print("\nSTEP 5: Building U-Net model...")

class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()

        # ENCODER — shrinks image, extracts features
        self.enc1 = self.block(1,  32)
        self.enc2 = self.block(32, 64)
        self.enc3 = self.block(64, 128)

        self.pool = nn.MaxPool2d(2)

        # BOTTLENECK — deepest part
        self.bottleneck = self.block(128, 256)

        # DECODER — grows image back, draws the mask
        self.up3    = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3   = self.block(256, 128)

        self.up2    = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2   = self.block(128, 64)

        self.up1    = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1   = self.block(64, 32)

        # Final layer — outputs the segmentation mask
        self.final  = nn.Conv2d(32, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Encoder path
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        # Bottleneck
        b  = self.bottleneck(self.pool(e3))

        # Decoder path with skip connections
        d3 = self.dec3(torch.cat([self.up3(b),  e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.sigmoid(self.final(d1))

model = UNet().to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"U-Net built! Total parameters: {total_params:,}")

# ─────────────────────────────────────────
# STEP 6: Dice Loss
# Dice loss measures how much the predicted
# mask overlaps with the real tumor mask
# ─────────────────────────────────────────
def dice_loss(pred, target, smooth=1.0):
    intersection = (pred * target).sum()
    return 1 - (2 * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def dice_score(pred, target, smooth=1.0):
    pred_bin     = (pred > 0.5).float()
    intersection = (pred_bin * target).sum()
    return (2 * intersection + smooth) / (pred_bin.sum() + target.sum() + smooth)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ─────────────────────────────────────────
# STEP 7: Train the U-Net
# ─────────────────────────────────────────
print(f"\nSTEP 7: Training U-Net for {EPOCHS} epochs...")
print("=" * 60)

train_losses = []
test_losses  = []
dice_scores  = []

for epoch in range(EPOCHS):

    # Training
    model.train()
    total_loss = 0
    for images, masks in train_loader:
        images = images.to(device)
        masks  = masks.to(device)

        optimizer.zero_grad()
        preds = model(images)
        loss  = dice_loss(preds, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)

    # Testing
    model.eval()
    test_loss  = 0
    total_dice = 0
    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            masks  = masks.to(device)
            preds  = model(images)
            test_loss  += dice_loss(preds, masks).item()
            total_dice += dice_score(preds, masks).item()

    test_loss  = test_loss  / len(test_loader)
    avg_dice   = total_dice / len(test_loader)

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    dice_scores.append(avg_dice)

    print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} | "
          f"Test Loss: {test_loss:.4f} | "
          f"Dice Score: {avg_dice:.4f}")

    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        ckpt = os.path.join(OUTPUT_FOLDER, f"unet_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), ckpt)
        print(f"  Checkpoint saved: {ckpt}")

# ─────────────────────────────────────────
# STEP 8: Save Final Model
# ─────────────────────────────────────────
seg_model_path = os.path.join(OUTPUT_FOLDER, "unet_segmentation_final.pth")
torch.save(model.state_dict(), seg_model_path)
print(f"\nFinal U-Net saved: {seg_model_path}")

# ─────────────────────────────────────────
# STEP 9: Visualize Segmentation Results
# ─────────────────────────────────────────
print("\nSTEP 9: Saving segmentation preview...")

model.eval()
sample_images = torch.tensor(X_test[:5]).unsqueeze(1).to(device)
with torch.no_grad():
    sample_preds = model(sample_images).cpu().numpy()

fig, axes = plt.subplots(3, 5, figsize=(20, 12), facecolor='#0F1B2D')
fig.suptitle('U-Net Segmentation Results\nRow 1: Original | Row 2: True Mask | Row 3: AI Predicted Mask',
             color='white', fontsize=13, fontweight='bold')

row_titles = ['Original Scan', 'True Mask', 'AI Prediction']
for col in range(5):
    # Row 1: original scan
    axes[0, col].imshow(X_test[col], cmap='gray')
    axes[0, col].set_title(f'Slice {col+1}', color='#2DD4BF', fontsize=9)
    axes[0, col].axis('off')

    # Row 2: true mask
    axes[1, col].imshow(y_test[col], cmap='hot')
    axes[1, col].axis('off')

    # Row 3: AI predicted mask
    axes[2, col].imshow(sample_preds[col, 0], cmap='hot')
    axes[2, col].axis('off')

for row, title in enumerate(row_titles):
    axes[row, 0].set_ylabel(title, color='#2DD4BF',
                            fontsize=10, fontweight='bold')

plt.tight_layout()
seg_viz = "data/visualizations/segmentation_results.png"
plt.savefig(seg_viz, dpi=100, bbox_inches='tight', facecolor='#0F1B2D')
plt.close()
print(f"Segmentation preview saved: {seg_viz}")

# ─────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("SEGMENTATION COMPLETE!")
print("=" * 60)
print(f"Final Dice Score : {dice_scores[-1]:.4f}  (1.0 = perfect)")
print(f"Model saved to   : {seg_model_path}")
print(f"Preview saved to : {seg_viz}")
print("=" * 60)
print("\nNext step: Stage 5 - Explainability (Grad-CAM)!")