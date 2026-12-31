from pathlib import Path
import cv2, pandas as pd, torch

root = Path.cwd()
print(f"PyTorch: {torch.__version__} | OpenCV: {cv2.__version__} | MPS: {torch.backends.mps.is_available()}")
for rel in ["datasets/classification", "datasets/segmentation", "datasets/radiology_reports"]:
    p = root / rel
    print(f"{rel} -> exists={p.exists()} | items={len(list(p.iterdir())) if p.exists() else 0}")
