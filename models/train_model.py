"""
Virtual Biopsy Project — Stage 3
Tumor Detection Model Training
Uses your preprocessed BraTS20 JPG slices
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────
PROCESSED_FOLDER = "data/processed/"
OUTPUT_FOLDER    = "models/"
BATCH_SIZE       = 8
EPOCHS           = 20
LEARNING_RATE    = 0.001
IMG_SIZE         = 128

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs("data/visualizations/", exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ─────────────────────────────────────────
# STEP 1: Load preprocessed data
# ─────────────────────────────────────────
print("\nSTEP 1: Loading preprocessed data...")

all_slices = []
all_labels = []

npz_files = [f for f in os.listdir(PROCESSED_FOLDER) if f.endswith('.npz')]
print(f"Found {len(npz_files)} processed files")

for fname in npz_files:
    data   = np.load(os.path.join(PROCESSED_FOLDER, fname))
    volume = data['image']  # shape: (155, 128, 128)

    for i, slice_2d in enumerate(volume):
        all_slices.append(slice_2d)

        # Label slices based on brightness
        # Bright slices (high mean) = tumor present
        # Dark slices (low mean)    = no tumor
        mean_brightness = slice_2d.mean()
        if mean_brightness > 0.15:
            all_labels.append(1)  # tumor present
        else:
            all_labels.append(0)  # no tumor

all_slices = np.array(all_slices, dtype=np.float32)
all_labels = np.array(all_labels, dtype=np.int64)

tumor_count    = all_labels.sum()
no_tumor_count = len(all_labels) - tumor_count
print(f"Total slices   : {len(all_slices)}")
print(f"Tumor slices   : {tumor_count}")
print(f"No-tumor slices: {no_tumor_count}")

# ─────────────────────────────────────────
# STEP 2: Split into train and test sets
# ─────────────────────────────────────────
print("\nSTEP 2: Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    all_slices, all_labels,
    test_size=0.2,       # 20% for testing
    random_state=42,
    stratify=all_labels  # keep tumor ratio balanced
)

print(f"Training slices : {len(X_train)}")
print(f"Testing slices  : {len(X_test)}")

# ─────────────────────────────────────────
# STEP 3: Create PyTorch Dataset
# ─────────────────────────────────────────
class BrainScanDataset(Dataset):
    def __init__(self, images, labels):
        # Add channel dimension: (N, 128, 128) → (N, 1, 128, 128)
        self.images = torch.tensor(images).unsqueeze(1)
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

train_dataset = BrainScanDataset(X_train, y_train)
test_dataset  = BrainScanDataset(X_test,  y_test)

train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print(f"\nTrain batches: {len(train_loader)}")
print(f"Test batches : {len(test_loader)}")

# ─────────────────────────────────────────
# STEP 4: Build the CNN Model
# ─────────────────────────────────────────
print("\nSTEP 4: Building model...")

class TumorDetector(nn.Module):
    def __init__(self):
        super(TumorDetector, self).__init__()

        # Convolutional layers — extract features from scan
        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),        # 128 → 64

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),        # 64 → 32

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),        # 32 → 16

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),        # 16 → 8
        )

        # Fully connected layers — make final decision
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),        # prevent overfitting
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)       # 2 outputs: tumor or no tumor
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

model = TumorDetector().to(device)
print("Model built successfully!")
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

# ─────────────────────────────────────────
# STEP 5: Setup Training
# ─────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# ─────────────────────────────────────────
# STEP 6: Train the Model
# ─────────────────────────────────────────
print(f"\nSTEP 6: Training for {EPOCHS} epochs...")
print("=" * 50)

train_losses = []
test_losses  = []
train_accs   = []
test_accs    = []

for epoch in range(EPOCHS):

    # --- Training phase ---
    model.train()
    total_loss    = 0
    correct       = 0
    total         = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        predicted   = outputs.argmax(dim=1)
        correct    += (predicted == labels).sum().item()
        total      += labels.size(0)

    train_loss = total_loss / len(train_loader)
    train_acc  = 100 * correct / total

    # --- Testing phase ---
    model.eval()
    test_loss  = 0
    correct    = 0
    total      = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images  = images.to(device)
            labels  = labels.to(device)
            outputs = model(images)
            loss    = criterion(outputs, labels)

            test_loss += loss.item()
            predicted  = outputs.argmax(dim=1)
            correct   += (predicted == labels).sum().item()
            total     += labels.size(0)

    test_loss = test_loss / len(test_loader)
    test_acc  = 100 * correct / total

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)

    scheduler.step()

    print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | "
          f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.1f}%")

    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        ckpt_path = os.path.join(OUTPUT_FOLDER, f"checkpoint_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"  Checkpoint saved: {ckpt_path}")

# ─────────────────────────────────────────
# STEP 7: Save final model
# ─────────────────────────────────────────
final_model_path = os.path.join(OUTPUT_FOLDER, "tumor_detector_final.pth")
torch.save(model.state_dict(), final_model_path)
print(f"\nFinal model saved: {final_model_path}")

# ─────────────────────────────────────────
# STEP 8: Plot training results
# ─────────────────────────────────────────
print("\nSTEP 8: Saving training charts...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor='#0F1B2D')
fig.suptitle('Model Training Results', color='white', fontsize=14, fontweight='bold')

# Loss chart
axes[0].plot(train_losses, color='#2DD4BF', linewidth=2, label='Train Loss')
axes[0].plot(test_losses,  color='#F97316', linewidth=2, label='Test Loss')
axes[0].set_title('Loss over Epochs', color='white')
axes[0].set_xlabel('Epoch', color='white')
axes[0].set_ylabel('Loss',  color='white')
axes[0].legend()
axes[0].set_facecolor('#1A2E45')
axes[0].tick_params(colors='white')

# Accuracy chart
axes[1].plot(train_accs, color='#2DD4BF', linewidth=2, label='Train Accuracy')
axes[1].plot(test_accs,  color='#F97316', linewidth=2, label='Test Accuracy')
axes[1].set_title('Accuracy over Epochs', color='white')
axes[1].set_xlabel('Epoch',    color='white')
axes[1].set_ylabel('Accuracy', color='white')
axes[1].legend()
axes[1].set_facecolor('#1A2E45')
axes[1].tick_params(colors='white')

plt.tight_layout()
chart_path = "data/visualizations/training_results.png"
plt.savefig(chart_path, dpi=100, bbox_inches='tight', facecolor='#0F1B2D')
plt.close()
print(f"Charts saved: {chart_path}")

# ─────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("TRAINING COMPLETE!")
print("=" * 50)
print(f"Final Train Accuracy : {train_accs[-1]:.1f}%")
print(f"Final Test Accuracy  : {test_accs[-1]:.1f}%")
print(f"Model saved to       : {final_model_path}")
print(f"Charts saved to      : {chart_path}")
print("=" * 50)
print("\nNext step: Run Stage 4 - Segmentation!")