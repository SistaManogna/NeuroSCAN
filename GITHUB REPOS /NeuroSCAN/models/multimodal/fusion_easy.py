# Imports standard libraries for paths, tables, images, and PyTorch.
from pathlib import Path
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

# Picks Apple Silicon GPU (mps) if available, otherwise uses CPU.
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Running Multimodal Fusion on:", device)

# Class names matching Dataset 1 classification order.
class_names = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]

# Loads the test MRI split and the NLP report summary from Phase 5.
test_df = pd.read_csv("outputs/test_split.csv")
nlp_df = pd.read_csv("outputs/nlp_summary.csv")

# Finds the image path column automatically.
img_col = next((c for c in ["image_path", "img_path", "path", "filepath"] if c in test_df.columns), test_df.columns[0])

# Image preprocessing matching ResNet18 training.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Builds ResNet18 and loads the saved weights from Phase 3.
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load("saved_models/resnet18_best.pth", map_location=device))
model = model.to(device)
model.eval()

# Runs late fusion on the first 4 test images paired with 4 NLP report rows.
results = []
num_pairs = min(4, len(test_df), len(nlp_df))

for i in range(num_pairs):
    img_path = test_df.iloc[i][img_col]
    image = Image.open(img_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    # Gets image prediction and confidence score from ResNet18.
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        img_pred = class_names[pred_idx]
        img_conf = float(probs[pred_idx].item())

    # Reads the structured NLP features from Phase 5.
    report_text = str(nlp_df.iloc[i]["report"])
    found_terms = str(nlp_df.iloc[i]["found_terms"])
    has_negation = bool(nlp_df.iloc[i]["has_negation"])

    # Simple negation-aware fusion rule: flags disagreement for human review.
    img_says_tumor = img_pred != "no_tumor"
    text_says_no_tumor = has_negation and any(w in report_text for w in ["tumor", "mass", "lesion"])

    if img_says_tumor and text_says_no_tumor:
        final_status = "Review Needed (Conflict: Image suggests tumor, text negates it)"
    elif img_says_tumor and found_terms != "none":
        final_status = "Aligned (Tumor indicators in both image and text)"
    elif not img_says_tumor and text_says_no_tumor:
        final_status = "Aligned (No tumor indicators)"
    else:
        final_status = "Review Needed (Mixed or limited evidence)"

    results.append({
        "image_file": Path(img_path).name,
        "image_pred": img_pred,
        "image_conf": round(img_conf, 4),
        "nlp_terms": found_terms,
        "nlp_negation": has_negation,
        "fusion_decision": final_status,
    })

# Saves the multimodal fusion output table to outputs/.
Path("outputs").mkdir(exist_ok=True)
out_df = pd.DataFrame(results)
out_df.to_csv("outputs/phase6_multimodal_demo.csv", index=False)

print("\n=== Phase 6 Multimodal Fusion Results ===")
print(out_df.to_string(index=False))
print("\nSaved fusion demo to outputs/phase6_multimodal_demo.csv")
