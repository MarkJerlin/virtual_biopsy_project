import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INPUT_FOLDER  = "data/raw/brats/BraTS20-Training-001-flair/"
OUTPUT_FOLDER = "data/processed/"
IMG_SIZE      = (128, 128)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs("data/visualizations/", exist_ok=True)

print("=" * 50)
print("STEP 1: Loading slices...")

if not os.path.exists(INPUT_FOLDER):
    print(f"ERROR: Folder not found: {INPUT_FOLDER}")
    exit()

jpg_files = sorted([
    f for f in os.listdir(INPUT_FOLDER)
    if f.endswith('.jpg') or f.endswith('.png')
])

if len(jpg_files) == 0:
    print("ERROR: No JPG files found in folder!")
    exit()

print(f"Found {len(jpg_files)} slice images")

volume = []
for fname in jpg_files:
    img_path = os.path.join(INPUT_FOLDER, fname)
    img = Image.open(img_path).convert('L')
    volume.append(np.array(img))

volume = np.array(volume)
print(f"Volume shape: {volume.shape}")

print("\nSTEP 2: Normalizing...")
mean = volume.mean()
std  = volume.std()
volume_norm = (volume - mean) / std if std > 0 else volume.astype(np.float32)
print(f"Done - mean={volume_norm.mean():.3f}, std={volume_norm.std():.3f}")

print("\nSTEP 3: Resizing to 128x128...")
resized = []
for i in range(volume_norm.shape[0]):
    slice_img = Image.fromarray(volume_norm[i])
    slice_resized = slice_img.resize(IMG_SIZE, Image.BILINEAR)
    resized.append(np.array(slice_resized))
volume_resized = np.array(resized)
print(f"Resized shape: {volume_resized.shape}")

print("\nSTEP 4: Augmenting...")
volume_flip_lr = np.flip(volume_resized, axis=2).copy()
volume_flip_ud = np.flip(volume_resized, axis=1).copy()
volume_rot90   = np.rot90(volume_resized, k=1, axes=(1, 2)).copy()
print("Created 3 augmented copies")

print("\nSTEP 5: Saving...")
patient_id = "BraTS20_Training_001"
np.savez_compressed(os.path.join(OUTPUT_FOLDER, f"{patient_id}_original.npz"), image=volume_resized)
np.savez_compressed(os.path.join(OUTPUT_FOLDER, f"{patient_id}_flip_lr.npz"),  image=volume_flip_lr)
np.savez_compressed(os.path.join(OUTPUT_FOLDER, f"{patient_id}_flip_ud.npz"),  image=volume_flip_ud)
np.savez_compressed(os.path.join(OUTPUT_FOLDER, f"{patient_id}_rot90.npz"),    image=volume_rot90)
print(f"Saved 4 files to: {OUTPUT_FOLDER}")

print("\nSTEP 6: Saving preview image...")
fig, axes = plt.subplots(4, 5, figsize=(20, 16), facecolor='#0F1B2D')
fig.suptitle('Preprocessed BraTS20 Patient 001 FLAIR', color='white', fontsize=14, fontweight='bold')
slice_indices = [50, 65, 75, 85, 100]
row_labels    = ['Original', 'Flip L-R', 'Flip U-D', 'Rot 90']
all_volumes   = [volume_resized, volume_flip_lr, volume_flip_ud, volume_rot90]
for row, (vol, label) in enumerate(zip(all_volumes, row_labels)):
    for col, sl in enumerate(slice_indices):
        ax = axes[row, col]
        ax.imshow(vol[sl], cmap='gray')
        if col == 0:
            ax.set_ylabel(label, color='#2DD4BF', fontsize=10, fontweight='bold')
        ax.set_title(f'Slice {sl}', color='#64748B', fontsize=8)
        ax.axis('off')
plt.tight_layout()
plt.savefig("data/visualizations/preprocessed_check.png", dpi=100,
            bbox_inches='tight', facecolor='#0F1B2D')
plt.close()
print("Preview saved!")

print("\n" + "=" * 50)
print("PREPROCESSING COMPLETE!")
print("=" * 50)
print(f"Slices loaded :  {len(jpg_files)}")
print(f"Output shape  :  {volume_resized.shape}")
print(f"Files saved to:  {OUTPUT_FOLDER}")
print("=" * 50)