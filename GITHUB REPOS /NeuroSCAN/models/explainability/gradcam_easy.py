# Imports standard libraries for paths, tables, images, and PyTorch.
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

# Picks Apple Silicon GPU (mps) if available, otherwise uses CPU.
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Running Grad-CAM on:", device)

# Class names matching Dataset 1 classification order.
class_names = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]

# Loads the saved test split and locates the image path column.
test_df = pd.read_csv("outputs/test_split.csv")
img_col = next((c for c in ["image_path", "img_path", "path", "filepath"] if c in test_df.columns), test_df.columns[0])

# Image preprocessing matching ResNet18 training.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Builds ResNet18 and loads the Phase 3 checkpoint.
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load("saved_models/resnet18_best.pth", map_location=device))
model = model.to(device)
model.eval()

# Stores activations and gradients from the last convolutional block.
activations = {}
gradients = {}

def forward_hook(module, inp, out):
    activations["value"] = out

def backward_hook(module, grad_in, grad_out):
    gradients["value"] = grad_out[0]

target_layer = model.layer4[-1]
target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# Generates side-by-side MRI + heatmap overlays for the first 4 test scans.
out_dir = Path("outputs/gradcam")
out_dir.mkdir(parents=True, exist_ok=True)
rows = []

for i in range(min(4, len(test_df))):
    img_path = Path(str(test_df.iloc[i][img_col]))
    orig = Image.open(img_path).convert("RGB").resize((224, 224))
    tensor = transform(orig).unsqueeze(0).to(device)

    model.zero_grad()
    logits = model(tensor)
    pred_idx = int(torch.argmax(logits, dim=1).item())
    conf = float(torch.softmax(logits, dim=1)[0, pred_idx].item())

    # Backpropagates only from the predicted class score.
    logits[0, pred_idx].backward()

    grads = gradients["value"].detach().cpu().numpy()[0]
    acts = activations["value"].detach().cpu().numpy()[0]
    weights = grads.mean(axis=(1, 2))

    cam = np.maximum(0.0, (weights[:, None, None] * acts).sum(axis=0))
    if cam.max() > 0:
        cam = cam / cam.max()

    heatmap = Image.fromarray(np.uint8(cam * 255)).resize((224, 224), Image.BILINEAR)
    heat_arr = np.array(heatmap, dtype=np.float32) / 255.0
    orig_arr = np.array(orig, dtype=np.float32)

    # Applies a simple red-tinted overlay without extra colormap dependencies.
    overlay_arr = orig_arr.copy()
    overlay_arr[:, :, 0] = np.clip(overlay_arr[:, :, 0] + heat_arr * 140.0, 0, 255)
    overlay_arr[:, :, 1] = np.clip(overlay_arr[:, :, 1] * (1.0 - 0.35 * heat_arr), 0, 255)
    overlay_arr[:, :, 2] = np.clip(overlay_arr[:, :, 2] * (1.0 - 0.35 * heat_arr), 0, 255)

    panel = Image.new("RGB", (448, 224))
    panel.paste(orig, (0, 0))
    panel.paste(Image.fromarray(overlay_arr.astype(np.uint8)), (224, 0))

    save_path = out_dir / f"{img_path.stem}_gradcam.png"
    panel.save(save_path)

    rows.append({
        "image_file": img_path.name,
        "pred_class": class_names[pred_idx],
        "confidence": round(conf, 4),
        "gradcam_panel": str(save_path),
    })

summary_df = pd.DataFrame(rows)
summary_df.to_csv("outputs/phase7_gradcam_summary.csv", index=False)
print(summary_df.to_string(index=False))
