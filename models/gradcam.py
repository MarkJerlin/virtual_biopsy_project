"""
Virtual Biopsy Project — Stage 5
Explainability using Grad-CAM
Shows WHICH parts of the scan the AI focused on
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

os.makedirs("data/visualizations/", exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ─────────────────────────────────────────
# STEP 1: Rebuild the same model from Stage 3
# ─────────────────────────────────────────
print("\nSTEP 1: Loading trained model...")

class TumorDetector(nn.Module):
    def __init__(self):
        super(TumorDetector, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32,  kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64,  kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

model = TumorDetector().to(device)
model.load_state_dict(torch.load(
    "models/tumor_detector_final.pth",
    map_location=device
))
model.eval()
print("Model loaded successfully!")

# ─────────────────────────────────────────
# STEP 2: Grad-CAM Implementation
# Grad-CAM finds which pixels the AI focused
# on most when making its decision
# ─────────────────────────────────────────
print("\nSTEP 2: Setting up Grad-CAM...")

class GradCAM:
    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None

        # Hook to capture gradients
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=1):
        # Forward pass
        output = self.model(input_tensor)

        # Backward pass for the target class
        self.model.zero_grad()
        output[0, class_idx].backward()

        # Calculate weights from gradients
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)

        # Weighted combination of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        # Resize to original image size
        cam = torch.nn.functional.interpolate(
            cam, size=(128, 128), mode='bilinear', align_corners=False
        )

        # Normalize to 0-1
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

# Attach Grad-CAM to last conv layer
target_layer = model.conv_layers[12]  # last Conv2d layer
gradcam      = GradCAM(model, target_layer)
print("Grad-CAM ready!")

# ─────────────────────────────────────────
# STEP 3: Load test scans
# ─────────────────────────────────────────
print("\nSTEP 3: Loading test scans...")

all_slices = []
npz_files  = sorted([
    f for f in os.listdir("data/processed/")
    if f.endswith('.npz')
])

for fname in npz_files:
    data   = np.load(os.path.join("data/processed/", fname))
    volume = data['image']
    for s in volume:
        all_slices.append(s)

all_slices = np.array(all_slices, dtype=np.float32)

# Pick 6 interesting slices from the middle (where tumor is)
test_indices = [300, 320, 340, 360, 380, 400]
test_slices  = all_slices[test_indices]
print(f"Selected {len(test_slices)} test slices")

# ─────────────────────────────────────────
# STEP 4: Generate Grad-CAM heatmaps
# ─────────────────────────────────────────
print("\nSTEP 4: Generating Grad-CAM heatmaps...")

heatmaps     = []
predictions  = []

for i, slice_2d in enumerate(test_slices):
    # Prepare input tensor
    tensor = torch.tensor(slice_2d).unsqueeze(0).unsqueeze(0).to(device)
    tensor.requires_grad_()

    # Get prediction
    with torch.no_grad():
        output = model(tensor)
        pred   = torch.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        confidence = pred[0, pred_class].item() * 100

    predictions.append((pred_class, confidence))

    # Generate heatmap (need gradients)
    tensor2 = torch.tensor(slice_2d).unsqueeze(0).unsqueeze(0).to(device)
    tensor2.requires_grad_(True)
    cam = gradcam.generate(tensor2, class_idx=1)
    heatmaps.append(cam)

    label = "TUMOR" if pred_class == 1 else "NO TUMOR"
    print(f"  Slice {test_indices[i]:3d}: {label} ({confidence:.1f}% confident)")

# ─────────────────────────────────────────
# STEP 5: Visualize results
# ─────────────────────────────────────────
print("\nSTEP 5: Creating visualizations...")

fig, axes = plt.subplots(3, 6, figsize=(24, 12), facecolor='#0F1B2D')
fig.suptitle(
    'Grad-CAM Explainability — WHERE did the AI look?\n'
    'Row 1: Original Scan  |  Row 2: Heatmap  |  Row 3: Overlay',
    color='white', fontsize=13, fontweight='bold'
)

for col in range(6):
    scan      = test_slices[col]
    heatmap   = heatmaps[col]
    pred_cls, conf = predictions[col]
    label     = "TUMOR" if pred_cls == 1 else "NO TUMOR"
    color     = "#F97316" if pred_cls == 1 else "#34D399"

    # Row 1: Original scan
    axes[0, col].imshow(scan, cmap='gray')
    axes[0, col].set_title(f'{label}\n{conf:.1f}%',
                            color=color, fontsize=9, fontweight='bold')
    axes[0, col].axis('off')

    # Row 2: Grad-CAM heatmap
    axes[1, col].imshow(heatmap, cmap='jet')
    axes[1, col].set_title('AI Focus Area', color='#2DD4BF', fontsize=8)
    axes[1, col].axis('off')

    # Row 3: Overlay — heatmap on top of scan
    axes[2, col].imshow(scan,    cmap='gray')
    axes[2, col].imshow(heatmap, cmap='jet', alpha=0.45)
    axes[2, col].set_title('Overlay', color='#2DD4BF', fontsize=8)
    axes[2, col].axis('off')

# Row labels
for row, label in enumerate(['Original', 'Heatmap', 'Overlay']):
    axes[row, 0].set_ylabel(label, color='#2DD4BF',
                             fontsize=11, fontweight='bold')

plt.tight_layout()
save_path = "data/visualizations/gradcam_results.png"
plt.savefig(save_path, dpi=100, bbox_inches='tight', facecolor='#0F1B2D')
plt.close()
print(f"Grad-CAM visualization saved: {save_path}")

# ─────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("EXPLAINABILITY COMPLETE!")
print("=" * 55)
for i, (pred_cls, conf) in enumerate(predictions):
    label = "TUMOR   " if pred_cls == 1 else "NO TUMOR"
    print(f"Slice {test_indices[i]:3d} → {label} | Confidence: {conf:.1f}%")
print("=" * 55)
print(f"Heatmap saved to: {save_path}")
print("Red/yellow areas = where AI focused most")
print("Blue areas       = AI ignored these regions")
print("=" * 55)
print("\nNext step: Stage 6 - Validation!")