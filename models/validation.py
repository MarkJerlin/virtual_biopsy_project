"""
Virtual Biopsy Project — Stage 6
Validation — Proving your AI actually works
Generates accuracy report with all key metrics
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

os.makedirs("data/visualizations/", exist_ok=True)
os.makedirs("data/reports/", exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ─────────────────────────────────────────
# STEP 1: Reload trained model
# ─────────────────────────────────────────
print("\nSTEP 1: Loading trained model...")

class TumorDetector(nn.Module):
    def __init__(self):
        super(TumorDetector, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32,  kernel_size=3, padding=1),
            nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64,  kernel_size=3, padding=1),
            nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 128),          nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 2)
        )
    def forward(self, x):
        return self.fc_layers(self.conv_layers(x))

model = TumorDetector().to(device)
model.load_state_dict(torch.load(
    "models/tumor_detector_final.pth",
    map_location=device
))
model.eval()
print("Model loaded!")

# ─────────────────────────────────────────
# STEP 2: Load ALL processed data
# ─────────────────────────────────────────
print("\nSTEP 2: Loading all data...")

all_slices = []
all_labels = []

for fname in sorted(os.listdir("data/processed/")):
    if not fname.endswith('.npz'):
        continue
    data   = np.load(os.path.join("data/processed/", fname))
    volume = data['image']
    for slice_2d in volume:
        all_slices.append(slice_2d)
        brightness = slice_2d.mean()
        all_labels.append(1 if brightness > 0.15 else 0)

all_slices = np.array(all_slices, dtype=np.float32)
all_labels = np.array(all_labels)
print(f"Total slices: {len(all_slices)}")
print(f"Tumor slices: {all_labels.sum()}")
print(f"Normal slices: {len(all_labels) - all_labels.sum()}")

# ─────────────────────────────────────────
# STEP 3: Run predictions on ALL data
# ─────────────────────────────────────────
print("\nSTEP 3: Running predictions...")

all_preds  = []
all_probs  = []

batch_size = 32
for i in range(0, len(all_slices), batch_size):
    batch = all_slices[i:i+batch_size]
    tensor = torch.tensor(batch).unsqueeze(1).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs  = torch.softmax(output, dim=1)[:, 1]
        preds  = output.argmax(dim=1)

    all_preds.extend(preds.cpu().numpy())
    all_probs.extend(probs.cpu().numpy())

    if i % 100 == 0:
        print(f"  Processed {min(i+batch_size, len(all_slices))}"
              f"/{len(all_slices)} slices...")

all_preds = np.array(all_preds)
all_probs = np.array(all_probs)
print("Predictions complete!")

# ─────────────────────────────────────────
# STEP 4: Calculate all metrics
# ─────────────────────────────────────────
print("\nSTEP 4: Calculating metrics...")

accuracy    = accuracy_score(all_labels, all_preds)  * 100
precision   = precision_score(all_labels, all_preds) * 100
recall      = recall_score(all_labels, all_preds)    * 100
f1          = f1_score(all_labels, all_preds)        * 100
auc_roc     = roc_auc_score(all_labels, all_probs)   * 100
cm          = confusion_matrix(all_labels, all_preds)

tn, fp, fn, tp = cm.ravel()
specificity = (tn / (tn + fp)) * 100
sensitivity = (tp / (tp + fn)) * 100

print(f"\n{'='*45}")
print(f"  VALIDATION RESULTS")
print(f"{'='*45}")
print(f"  Accuracy    : {accuracy:.1f}%   (overall correct)")
print(f"  Sensitivity : {sensitivity:.1f}%   (tumors caught)")
print(f"  Specificity : {specificity:.1f}%   (healthy correctly cleared)")
print(f"  Precision   : {precision:.1f}%   (correct when says tumor)")
print(f"  F1 Score    : {f1:.1f}%   (balance of precision+recall)")
print(f"  AUC-ROC     : {auc_roc:.1f}%   (overall performance)")
print(f"{'='*45}")
print(f"  True Positives  (caught tumors)   : {tp}")
print(f"  True Negatives  (correct normals) : {tn}")
print(f"  False Positives (false alarms)    : {fp}")
print(f"  False Negatives (missed tumors)   : {fn}")
print(f"{'='*45}")

# ─────────────────────────────────────────
# STEP 5: Save visual report
# ─────────────────────────────────────────
print("\nSTEP 5: Saving visual report...")

fig = plt.figure(figsize=(18, 12), facecolor='#0F1B2D')
fig.suptitle('Virtual Biopsy AI — Full Validation Report',
             color='white', fontsize=16, fontweight='bold')

# --- Chart 1: Confusion Matrix ---
ax1 = fig.add_subplot(2, 3, 1)
cm_display = np.array([[tn, fp], [fn, tp]])
im = ax1.imshow(cm_display, cmap='Blues')
ax1.set_xticks([0, 1])
ax1.set_yticks([0, 1])
ax1.set_xticklabels(['No Tumor', 'Tumor'], color='white')
ax1.set_yticklabels(['No Tumor', 'Tumor'], color='white')
ax1.set_xlabel('AI Prediction', color='white')
ax1.set_ylabel('Actual Label',  color='white')
ax1.set_title('Confusion Matrix', color='white', fontweight='bold')
for i in range(2):
    for j in range(2):
        ax1.text(j, i, str(cm_display[i, j]),
                 ha='center', va='center',
                 color='white', fontsize=16, fontweight='bold')
ax1.set_facecolor('#1A2E45')

# --- Chart 2: ROC Curve ---
ax2 = fig.add_subplot(2, 3, 2)
fpr, tpr, _ = roc_curve(all_labels, all_probs)
ax2.plot(fpr, tpr, color='#2DD4BF', linewidth=2,
         label=f'AUC = {auc_roc/100:.3f}')
ax2.plot([0,1], [0,1], color='#64748B',
         linewidth=1, linestyle='--', label='Random')
ax2.set_xlabel('False Positive Rate', color='white')
ax2.set_ylabel('True Positive Rate',  color='white')
ax2.set_title('ROC Curve', color='white', fontweight='bold')
ax2.legend(facecolor='#1A2E45', labelcolor='white')
ax2.set_facecolor('#1A2E45')
ax2.tick_params(colors='white')

# --- Chart 3: Metrics Bar Chart ---
ax3 = fig.add_subplot(2, 3, 3)
metrics      = ['Accuracy', 'Sensitivity', 'Specificity',
                'Precision', 'F1 Score', 'AUC-ROC']
values       = [accuracy, sensitivity, specificity,
                precision, f1, auc_roc]
colors_list  = ['#2DD4BF','#F97316','#A78BFA',
                '#34D399','#FBBF24','#F472B6']
bars = ax3.bar(metrics, values, color=colors_list, edgecolor='none')
ax3.set_ylim(0, 110)
ax3.set_ylabel('Score (%)', color='white')
ax3.set_title('All Metrics', color='white', fontweight='bold')
ax3.tick_params(colors='white', axis='both')
ax3.set_facecolor('#1A2E45')
for bar, val in zip(bars, values):
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 1,
             f'{val:.1f}%', ha='center',
             color='white', fontsize=8, fontweight='bold')
plt.setp(ax3.get_xticklabels(), rotation=30,
         ha='right', color='white', fontsize=8)

# --- Chart 4: Score Summary Cards ---
ax4 = fig.add_subplot(2, 1, 2)
ax4.set_facecolor('#0F1B2D')
ax4.axis('off')
summary = [
    ("Tumor Detection\nAccuracy",    f"{accuracy:.1f}%",    '#2DD4BF'),
    ("Tumors Caught\nSensitivity",   f"{sensitivity:.1f}%", '#F97316'),
    ("False Alarms\nSpecificity",    f"{specificity:.1f}%", '#A78BFA'),
    ("AUC-ROC\nScore",               f"{auc_roc:.1f}%",     '#34D399'),
    ("F1 Score\nBalance",            f"{f1:.1f}%",          '#FBBF24'),
]
for i, (label, value, color) in enumerate(summary):
    x = 0.05 + i * 0.19
    ax4.add_patch(plt.Rectangle((x, 0.1), 0.17, 0.8,
                                 facecolor='#1A2E45',
                                 edgecolor=color, linewidth=2,
                                 transform=ax4.transAxes))
    ax4.text(x + 0.085, 0.62, value,
             transform=ax4.transAxes,
             ha='center', color=color,
             fontsize=20, fontweight='bold')
    ax4.text(x + 0.085, 0.30, label,
             transform=ax4.transAxes,
             ha='center', color='#CBD5E1',
             fontsize=9)

plt.tight_layout()
report_path = "data/visualizations/validation_report.png"
plt.savefig(report_path, dpi=100,
            bbox_inches='tight', facecolor='#0F1B2D')
plt.close()
print(f"Visual report saved: {report_path}")

# ─────────────────────────────────────────
# STEP 6: Save text report
# ─────────────────────────────────────────
report_txt = "data/reports/validation_report.txt"
with open(report_txt, 'w') as f:
    f.write("VIRTUAL BIOPSY AI — VALIDATION REPORT\n")
    f.write("=" * 45 + "\n")
    f.write(f"Accuracy    : {accuracy:.1f}%\n")
    f.write(f"Sensitivity : {sensitivity:.1f}%\n")
    f.write(f"Specificity : {specificity:.1f}%\n")
    f.write(f"Precision   : {precision:.1f}%\n")
    f.write(f"F1 Score    : {f1:.1f}%\n")
    f.write(f"AUC-ROC     : {auc_roc:.1f}%\n")
    f.write("=" * 45 + "\n")
    f.write(f"True Positives  : {tp}\n")
    f.write(f"True Negatives  : {tn}\n")
    f.write(f"False Positives : {fp}\n")
    f.write(f"False Negatives : {fn}\n")
print(f"Text report saved: {report_txt}")

# ─────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 45)
print("VALIDATION COMPLETE!")
print("=" * 45)
print(f"Accuracy    : {accuracy:.1f}%")
print(f"Sensitivity : {sensitivity:.1f}%")
print(f"Specificity : {specificity:.1f}%")
print(f"AUC-ROC     : {auc_roc:.1f}%")
print("=" * 45)
print("\nNext step: Stage 7 - Deployment!")