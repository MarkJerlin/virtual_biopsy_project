"""
Virtual Biopsy Project — Stage 7 UPGRADED
Web App with Tumor Location Heatmap
Shows doctors exactly WHERE the tumor is
"""

from flask import Flask, request, jsonify, render_template_string
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import io
import base64
import cv2
import os

app    = Flask(__name__)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ─────────────────────────────────────────
# Model Definition
# ─────────────────────────────────────────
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
print("✅ Model loaded!")

# ─────────────────────────────────────────
# Grad-CAM — finds WHERE tumor is
# ─────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model       = model
        self.gradients   = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, m, i, o):
        self.activations = o.detach()

    def _save_gradient(self, m, gi, go):
        self.gradients = go[0].detach()

    def generate(self, tensor, class_idx=1):
        output = self.model(tensor)
        self.model.zero_grad()
        output[0, class_idx].backward()
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)
        cam     = torch.relu(cam)
        cam     = nn.functional.interpolate(
            cam, size=(128, 128), mode='bilinear', align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

gradcam = GradCAM(model, model.conv_layers[12])

# ─────────────────────────────────────────
# Helper — image to base64 for browser
# ─────────────────────────────────────────
def img_to_base64(img_array):
    _, buffer = cv2.imencode('.png', img_array)
    return base64.b64encode(buffer).decode('utf-8')

# ─────────────────────────────────────────
# HTML Page
# ─────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Virtual Biopsy AI</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body {
    background:#0A1628;
    color:white;
    font-family:'Segoe UI',sans-serif;
    min-height:100vh;
    padding:24px;
}
.header {
    text-align:center;
    margin-bottom:32px;
}
.header h1 { color:#2DD4BF; font-size:32px; margin-bottom:6px; }
.header p  { color:#64748B; font-size:14px; }
.main {
    max-width:1100px;
    margin:0 auto;
    display:grid;
    grid-template-columns:1fr 1fr;
    gap:24px;
}
.panel {
    background:#132338;
    border-radius:16px;
    padding:28px;
    border:1px solid #1E3A5F;
}
.panel h2 { color:#2DD4BF; font-size:16px; margin-bottom:18px; }
.upload-zone {
    border:2px dashed #1E3A5F;
    border-radius:12px;
    padding:36px;
    text-align:center;
    cursor:pointer;
    transition:all 0.3s;
    margin-bottom:18px;
}
.upload-zone:hover { border-color:#2DD4BF; background:#0A1628; }
.upload-zone input { display:none; }
.upload-icon { font-size:40px; margin-bottom:10px; }
.upload-text { color:#64748B; font-size:13px; }
.btn {
    background:#0D9488;
    color:white;
    border:none;
    padding:14px;
    border-radius:10px;
    font-size:15px;
    cursor:pointer;
    width:100%;
    font-weight:bold;
    transition:background 0.3s;
    margin-top:8px;
}
.btn:hover    { background:#0F766E; }
.btn:disabled { background:#1E3A5F; cursor:not-allowed; }
.preview-img {
    width:100%;
    border-radius:10px;
    margin-top:16px;
    border:1px solid #1E3A5F;
    display:none;
}

/* Result panel */
.result-panel { display:none; }
.verdict {
    text-align:center;
    padding:20px;
    border-radius:12px;
    margin-bottom:20px;
}
.verdict.tumor    { background:rgba(249,115,22,0.15); border:1px solid #F97316; }
.verdict.notumor  { background:rgba(52,211,153,0.15); border:1px solid #34D399; }
.verdict-icon  { font-size:40px; margin-bottom:8px; }
.verdict-title { font-size:22px; font-weight:bold; margin-bottom:6px; }
.verdict.tumor   .verdict-title { color:#F97316; }
.verdict.notumor .verdict-title { color:#34D399; }
.verdict-conf  { color:#CBD5E1; font-size:13px; }
.bar-wrap {
    background:#0A1628;
    border-radius:999px;
    height:10px;
    margin-top:10px;
    overflow:hidden;
}
.bar-fill {
    height:100%;
    border-radius:999px;
    transition:width 0.6s;
}
.tumor-bar   { background:#F97316; }
.notumor-bar { background:#34D399; }

.metrics {
    display:grid;
    grid-template-columns:repeat(3,1fr);
    gap:10px;
    margin-bottom:20px;
}
.metric {
    background:#0A1628;
    padding:14px;
    border-radius:10px;
    text-align:center;
}
.metric-val   { font-size:20px; font-weight:bold; color:#2DD4BF; }
.metric-label { font-size:10px; color:#64748B; margin-top:4px; }

/* Heatmap images */
.scan-grid {
    display:grid;
    grid-template-columns:1fr 1fr;
    gap:12px;
}
.scan-card { background:#0A1628; border-radius:10px; overflow:hidden; }
.scan-card img { width:100%; display:block; }
.scan-label {
    padding:8px;
    font-size:11px;
    color:#64748B;
    text-align:center;
}

/* Location info */
.location-box {
    background:#0A1628;
    border-radius:10px;
    padding:16px;
    margin-top:16px;
}
.location-box h3 { color:#2DD4BF; font-size:13px; margin-bottom:12px; }
.location-row {
    display:flex;
    justify-content:space-between;
    padding:6px 0;
    border-bottom:1px solid #1E3A5F;
    font-size:12px;
}
.location-row:last-child { border:none; }
.loc-key   { color:#64748B; }
.loc-val   { color:#CBD5E1; font-weight:bold; }
.loc-val.high { color:#F97316; }
.loc-val.med  { color:#FBBF24; }
.loc-val.low  { color:#34D399; }

.loading {
    text-align:center;
    padding:40px;
    color:#64748B;
    display:none;
}
.spinner {
    font-size:36px;
    animation:spin 1s linear infinite;
    display:block;
    margin-bottom:12px;
}
@keyframes spin { to { transform:rotate(360deg); } }

.full-width { grid-column:1/-1; }
</style>
</head>
<body>

<div class="header">
    <h1>🧠 Virtual Biopsy AI</h1>
    <p>Upload a brain MRI slice — AI detects AND locates the tumor</p>
</div>

<div class="main">

    <!-- LEFT: Upload -->
    <div class="panel">
        <h2>📂 Upload Brain Scan</h2>
        <div class="upload-zone"
             onclick="document.getElementById('fileInput').click()">
            <input type="file" id="fileInput" accept=".jpg,.jpeg,.png"
                   onchange="handleFile(event)">
            <div class="upload-icon">🔬</div>
            <p class="upload-text">
                Click to upload a brain MRI slice<br>
                JPG or PNG format
            </p>
        </div>
        <img id="previewImg" class="preview-img">
        <button class="btn" id="analyzeBtn"
                onclick="analyze()" disabled>
            🔍 Analyze Scan
        </button>
    </div>

    <!-- RIGHT: Results -->
    <div class="panel" id="rightPanel">
        <h2>📊 AI Analysis Results</h2>

        <div class="loading" id="loading">
            <span class="spinner">⚙️</span>
            AI is analyzing your scan...
        </div>

        <div class="result-panel" id="resultPanel">

            <!-- Verdict -->
            <div class="verdict" id="verdictBox">
                <div class="verdict-icon"  id="verdictIcon"></div>
                <div class="verdict-title" id="verdictTitle"></div>
                <div class="verdict-conf"  id="verdictConf"></div>
                <div class="bar-wrap">
                    <div class="bar-fill" id="barFill"></div>
                </div>
            </div>

            <!-- Metrics -->
            <div class="metrics">
                <div class="metric">
                    <div class="metric-val">98.9%</div>
                    <div class="metric-label">Model Accuracy</div>
                </div>
                <div class="metric">
                    <div class="metric-val">100%</div>
                    <div class="metric-label">Sensitivity</div>
                </div>
                <div class="metric">
                    <div class="metric-val" id="confVal"></div>
                    <div class="metric-label">This Scan</div>
                </div>
            </div>

            <!-- Scan images -->
            <div class="scan-grid">
                <div class="scan-card">
                    <img id="origImg">
                    <div class="scan-label">
                        Original MRI Scan
                    </div>
                </div>
                <div class="scan-card">
                    <img id="heatmapImg">
                    <div class="scan-label">
                        AI Focus Heatmap
                    </div>
                </div>
                <div class="scan-card">
                    <img id="overlayImg">
                    <div class="scan-label">
                        Tumor Location Overlay
                    </div>
                </div>
                <div class="scan-card">
                    <img id="boundaryImg">
                    <div class="scan-label">
                        Tumor Boundary Outline
                    </div>
                </div>
            </div>

            <!-- Location details -->
            <div class="location-box" id="locationBox">
                <h3>📍 Tumor Location Analysis</h3>
                <div class="location-row">
                    <span class="loc-key">Location in Brain</span>
                    <span class="loc-val" id="locPosition"></span>
                </div>
                <div class="location-row">
                    <span class="loc-key">Estimated Size</span>
                    <span class="loc-val" id="locSize"></span>
                </div>
                <div class="location-row">
                    <span class="loc-key">Intensity Level</span>
                    <span class="loc-val" id="locIntensity"></span>
                </div>
                <div class="location-row">
                    <span class="loc-key">Coverage</span>
                    <span class="loc-val" id="locCoverage"></span>
                </div>
                <div class="location-row">
                    <span class="loc-key">AI Recommendation</span>
                    <span class="loc-val" id="locRec"></span>
                </div>
            </div>

        </div>

        <!-- Default message -->
        <div id="defaultMsg" style="text-align:center;
             color:#64748B; padding:40px;">
            <div style="font-size:48px;margin-bottom:16px;">🔬</div>
            Upload a scan and click Analyze<br>to see results here
        </div>
    </div>

</div><!-- end .main -->

<script>
let selectedFile = null;

function handleFile(e) {
    selectedFile = e.target.files[0];
    if (!selectedFile) return;
    const reader = new FileReader();
    reader.onload = ev => {
        const img = document.getElementById('previewImg');
        img.src = ev.target.result;
        img.style.display = 'block';
        document.getElementById('analyzeBtn').disabled = false;
        document.getElementById('resultPanel').style.display = 'none';
        document.getElementById('defaultMsg').style.display = 'block';
    };
    reader.readAsDataURL(selectedFile);
}

async function analyze() {
    if (!selectedFile) return;

    document.getElementById('loading').style.display    = 'block';
    document.getElementById('resultPanel').style.display = 'none';
    document.getElementById('defaultMsg').style.display  = 'none';
    document.getElementById('analyzeBtn').disabled       = true;

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
        const res  = await fetch('/predict', { method:'POST', body:formData });
        const data = await res.json();

        const isTumor = data.prediction === 'TUMOR';
        const conf    = data.confidence;

        // Verdict box
        const vbox = document.getElementById('verdictBox');
        vbox.className = `verdict ${isTumor ? 'tumor' : 'notumor'}`;
        document.getElementById('verdictIcon').textContent  =
            isTumor ? '⚠️' : '✅';
        document.getElementById('verdictTitle').textContent =
            isTumor ? 'Tumor Detected' : 'No Tumor Detected';
        document.getElementById('verdictConf').textContent  =
            `AI Confidence: ${conf.toFixed(1)}%`;
        document.getElementById('confVal').textContent =
            conf.toFixed(1) + '%';

        const bar = document.getElementById('barFill');
        bar.style.width     = conf + '%';
        bar.className = `bar-fill ${isTumor ? 'tumor-bar' : 'notumor-bar'}`;

        // Images
        document.getElementById('origImg').src     =
            'data:image/png;base64,' + data.original;
        document.getElementById('heatmapImg').src  =
            'data:image/png;base64,' + data.heatmap;
        document.getElementById('overlayImg').src  =
            'data:image/png;base64,' + data.overlay;
        document.getElementById('boundaryImg').src =
            'data:image/png;base64,' + data.boundary;

        // Location info
        const loc = data.location;
        document.getElementById('locPosition').textContent  = loc.position;
        document.getElementById('locSize').textContent      = loc.size;

        const intEl = document.getElementById('locIntensity');
        intEl.textContent = loc.intensity;
        intEl.className   = `loc-val ${
            loc.intensity==='High' ? 'high' :
            loc.intensity==='Medium' ? 'med' : 'low'
        }`;

        document.getElementById('locCoverage').textContent = loc.coverage;
        document.getElementById('locRec').textContent      = loc.recommendation;

        document.getElementById('locationBox').style.display =
            isTumor ? 'block' : 'none';

        document.getElementById('resultPanel').style.display = 'block';

    } catch(err) {
        alert('Error: ' + err.message);
        document.getElementById('defaultMsg').style.display = 'block';
    }

    document.getElementById('loading').style.display  = 'none';
    document.getElementById('analyzeBtn').disabled    = false;
}
</script>
</body>
</html>
"""

# ─────────────────────────────────────────
# Predict Route
# ─────────────────────────────────────────
@app.route('/')
def home():
    return render_template_string(HTML)

@app.route('/predict', methods=['POST'])
def predict():
    file  = request.files['file']
    image = Image.open(io.BytesIO(file.read())).convert('L')
    image = image.resize((128, 128))
    arr   = np.array(image, dtype=np.float32)

    # Normalize
    mean = arr.mean()
    std  = arr.std()
    if std > 0:
        arr_norm = (arr - mean) / std
    else:
        arr_norm = arr.copy()

    # Prediction
    tensor = torch.tensor(arr_norm).unsqueeze(0).unsqueeze(0).to(device)
    tensor.requires_grad_(True)
    with torch.no_grad():
        output     = model(tensor)
        probs      = torch.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        confidence = probs[0, pred_class].item() * 100

    # Grad-CAM heatmap
    tensor2 = torch.tensor(arr_norm).unsqueeze(0).unsqueeze(0).to(device)
    tensor2.requires_grad_(True)
    cam = gradcam.generate(tensor2, class_idx=1)

    # ── Build 4 visualizations ──

    # 1. Original scan (grayscale → RGB)
    orig_gray  = ((arr - arr.min()) /
                  (arr.max() - arr.min() + 1e-8) * 255).astype(np.uint8)
    orig_rgb   = cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR)

    # 2. Heatmap only
    heatmap_col = cv2.applyColorMap(
        (cam * 255).astype(np.uint8), cv2.COLORMAP_JET
    )

    # 3. Overlay — heatmap on scan
    overlay = cv2.addWeighted(orig_rgb, 0.55, heatmap_col, 0.45, 0)

    # 4. Boundary outline — draw contour around tumor region
    boundary   = orig_rgb.copy()
    thresh_map = (cam > 0.5).astype(np.uint8) * 255
    contours, _= cv2.findContours(
        thresh_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(boundary, contours, -1, (0, 255, 180), 2)

    # ── Location analysis ──
    tumor_pixels = (cam > 0.5).sum()
    total_pixels = cam.size
    coverage_pct = tumor_pixels / total_pixels * 100

    # Find center of tumor
    if tumor_pixels > 0:
        ys, xs  = np.where(cam > 0.5)
        center_x = xs.mean() / 128
        center_y = ys.mean() / 128
        h_pos    = ("Left hemisphere"   if center_x < 0.5
                    else "Right hemisphere")
        v_pos    = ("Superior (top)"    if center_y < 0.33
                    else "Middle region" if center_y < 0.66
                    else "Inferior (bottom)")
        position = f"{h_pos}, {v_pos}"
    else:
        position = "Not detected"

    # Size estimate
    size_px = tumor_pixels * (240/128)**2
    if size_px < 300:
        size_str = f"Small (~{int(size_px)} px²)"
    elif size_px < 1000:
        size_str = f"Medium (~{int(size_px)} px²)"
    else:
        size_str = f"Large (~{int(size_px)} px²)"

    # Intensity
    peak_val = cam.max()
    intensity = ("High"   if peak_val > 0.75
                 else "Medium" if peak_val > 0.4
                 else "Low")

    # Recommendation
    if pred_class == 1 and confidence > 90:
        rec = "⚠️ Urgent radiologist review"
    elif pred_class == 1:
        rec = "📋 Schedule follow-up scan"
    else:
        rec = "✅ Routine monitoring"

    return jsonify({
        'prediction' : 'TUMOR' if pred_class == 1 else 'NO TUMOR',
        'confidence' : confidence,
        'original'   : img_to_base64(orig_rgb),
        'heatmap'    : img_to_base64(heatmap_col),
        'overlay'    : img_to_base64(overlay),
        'boundary'   : img_to_base64(boundary),
        'location'   : {
            'position'      : position,
            'size'          : size_str,
            'intensity'     : intensity,
            'coverage'      : f"{coverage_pct:.1f}% of scan",
            'recommendation': rec,
        }
    })

if __name__ == '__main__':
    print("\n" + "=" * 45)
    print("  VIRTUAL BIOPSY AI — UPGRADED APP")
    print("=" * 45)
    print("  Open browser → http://127.0.0.1:5000")
    print("=" * 45)
    app.run(debug=True, host='0.0.0.0', port=5000)