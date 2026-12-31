# Imports libraries for the Streamlit UI, tables, images, serialization, and PyTorch.
from pathlib import Path
import pickle
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

# Sets page title and wide layout for NeuroScan.
st.set_page_config(page_title="NeuroScan", layout="wide")
st.title("NeuroScan — Brain MRI & Report Prototype")
st.caption("Educational/research prototype — not for clinical diagnosis.")

device = "mps" if torch.backends.mps.is_available() else "cpu"

# Loads class names safely from joblib/pickle or falls back to train_split.csv.
@st.cache_resource
def load_class_names():
    le_path = Path("saved_models/label_encoder.pkl")
    if le_path.exists():
        try:
            le = joblib.load(le_path)
            if hasattr(le, "classes_"):
                return [str(c) for c in le.classes_]
        except Exception:
            pass
        try:
            with open(le_path, "rb") as f:
                le = pickle.load(f)
            if hasattr(le, "classes_"):
                return [str(c) for c in le.classes_]
        except Exception:
            pass
    train_csv = Path("outputs/train_split.csv")
    if train_csv.exists():
        df = pd.read_csv(train_csv)
        lbl_col = next((c for c in ["label", "class", "target"] if c in df.columns), None)
        if lbl_col:
            return sorted(df[lbl_col].astype(str).unique().tolist())
    return ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]

class_names = load_class_names()

# Loads saved ResNet18 weights once per session.
@st.cache_resource
def load_resnet(num_classes):
    ckpt = Path("saved_models/resnet18_best.pth")
    if not ckpt.exists():
        return None
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model.to(device).eval()

# Sidebar controls for model choice, MRI upload, and radiology note.
model_choice = st.sidebar.selectbox("Classifier", ["SVM + HOG (svm_hog.pkl)", "ResNet18 (resnet18_best.pth)"])
uploaded = st.sidebar.file_uploader("Upload brain MRI scan", type=["png", "jpg", "jpeg", "tif", "tiff"])
note_text = st.sidebar.text_area("Radiology report note", value="No evidence of intracranial mass.")
st.sidebar.caption(f"Class order: {class_names}")

# Splits the app into live inference and saved pipeline audit tabs.
tab_live, tab_audit = st.tabs(["Live Analysis", "Pipeline Audit"])

with tab_live:
    if uploaded is None:
        st.info("Upload a brain MRI scan in the sidebar to run classification and view the probability bar chart.")
    else:
        img = Image.open(uploaded).convert("RGB")
        col_img, col_chart = st.columns([1, 1.4])

        with col_img:
            st.subheader("Uploaded MRI")
            st.image(img, width=300)

        with col_chart:
            st.subheader("Class Probability Breakdown")
            probs = None

            if model_choice.startswith("ResNet18"):
                model = load_resnet(len(class_names))
                if model is None:
                    st.warning("Checkpoint saved_models/resnet18_best.pth not found.")
                else:
                    # Runs ResNet18 inference and converts logits into class probabilities.
                    tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
                    x = tfm(img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
            else:
                svm_path = Path("saved_models/svm_hog.pkl")
                if not svm_path.exists():
                    st.warning("saved_models/svm_hog.pkl not found.")
                else:
                    svm = joblib.load(svm_path)
                    try:
                        from skimage.feature import hog
                        expected_n = getattr(svm, "n_features_in_", None)
                        if expected_n is None and hasattr(svm, "named_steps"):
                            for step in svm.named_steps.values():
                                if hasattr(step, "n_features_in_"):
                                    expected_n = step.n_features_in_
                                    break
                        # Matches 128x128 HOG (9 orientations, 8x8 cells, 2x2 blocks -> 8,100 features).
                        candidates = [
                            ((128, 128), (8, 8), (2, 2), 9),
                            ((128, 128), (16, 16), (2, 2), 9),
                            ((64, 64), (8, 8), (2, 2), 9),
                        ]
                        feat = None
                        for size, ppc, cpb, ori in candidates:
                            gray = np.asarray(img.convert("L").resize(size), dtype=np.float32) / 255.0
                            vec = hog(gray, orientations=ori, pixels_per_cell=ppc, cells_per_block=cpb, feature_vector=True).reshape(1, -1)
                            if expected_n is None or vec.shape[1] == expected_n:
                                feat = vec
                                break
                        if feat is None:
                            raise ValueError(f"Could not match expected {expected_n} HOG features.")
                        pred_idx = int(svm.predict(feat)[0])
                        probs = np.zeros(len(class_names), dtype=np.float32)
                        probs[pred_idx % len(class_names)] = 1.0
                    except Exception as exc:
                        st.warning(f"SVM HOG feature extraction unavailable: {exc}")

            if probs is not None:
                prob_df = pd.DataFrame({
                    "class": class_names[:len(probs)],
                    "probability": probs,
                }).set_index("class")

                top_idx = int(np.argmax(probs))
                top_label = prob_df.index[top_idx]
                st.metric("Top Prediction", top_label, f"{probs[top_idx]:.2%}")
                st.bar_chart(prob_df)

                # Flags a review warning if the image predicts a tumor while the note negates it.
                note_low = note_text.lower()
                has_neg = any(w in note_low.split() for w in ["no", "not", "without", "absent"])
                if "no_tumor" not in top_label.lower() and has_neg:
                    st.warning("Review Needed: Image suggests tumor while report note contains negation.")

                # Checks whether the note names a different tumor class than the model prediction.
                note_classes = [c for c in class_names if c.split("_")[0] in note_low]
                if note_classes and top_label not in note_classes:
                    st.warning(f"Review Needed: Note mentions {', '.join(note_classes)}, but image predicts {top_label}.")

with tab_audit:
    st.subheader("Saved Pipeline Outputs")
    for path in ["outputs/phase6_multimodal_demo.csv", "outputs/phase7_tabular_importance.csv", "outputs/nlp_summary.csv"]:
        p = Path(path)
        if p.exists():
            st.write(f"**{path}**")
            st.dataframe(pd.read_csv(p).head(10), use_container_width=True)

    gradcam_panels = sorted(Path("outputs/gradcam").glob("*_gradcam.png")) if Path("outputs/gradcam").exists() else []
    if gradcam_panels:
        st.subheader("Grad-CAM Overlays")
        st.image([str(p) for p in gradcam_panels[:4]], width=320)
