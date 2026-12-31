# Imports libraries for tables, images, metrics, and PyTorch.
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Picks Apple Silicon GPU (mps) if available, otherwise uses CPU.
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Running on:", device)

# Maps each tumor folder name to a number.
labels_map = {
    "glioma_tumor": 0,
    "meningioma_tumor": 1,
    "no_tumor": 2,
    "pituitary_tumor": 3,
}
class_names = list(labels_map.keys())

# Resizes scans to 224x224 and normalizes them the way pretrained ResNet18 expects.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Reads image paths and labels from your Phase 1 CSV files.
class BrainMRISet(Dataset):
    def __init__(self, csv_file):
        self.rows = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        return transform(img), labels_map[row["label"]]

# Creates batch loaders using your exact Phase 1 splits.
train_loader = DataLoader(BrainMRISet("outputs/train_split.csv"), batch_size=16, shuffle=True)
val_loader = DataLoader(BrainMRISet("outputs/val_split.csv"), batch_size=16)
test_loader = DataLoader(BrainMRISet("outputs/test_split.csv"), batch_size=16)

# Loads pretrained ResNet18 weights from torchvision.
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Freezes early layers so we only train the new final layer (faster on a laptop).
for param in model.parameters():
    param.requires_grad = False

# Replaces the original 1000-class output layer with our 4 tumor classes.
model.fc = nn.Linear(model.fc.in_features, 4)
model = model.to(device)

# Defines loss function and Adam optimizer (only updates the new final layer).
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

# Shared helper that predicts on validation or test data without updating weights.
def predict_loader(model, loader):
    model.eval()
    preds, truths = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            preds.extend(outputs.argmax(dim=1).cpu().tolist())
            truths.extend(labels.tolist())
    return truths, preds

# Trains for 8 epochs and saves the model with the best validation accuracy.
best_val_acc = 0.0
for epoch in range(1, 9):
    model.train()
    total_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    val_true, val_pred = predict_loader(model, val_loader)
    val_acc = accuracy_score(val_true, val_pred)
    print(f"Epoch {epoch}/8 | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "saved_models/resnet18_best.pth")

# Loads the best saved weights and evaluates on the unseen test split.
model.load_state_dict(torch.load("saved_models/resnet18_best.pth", map_location=device))
test_true, test_pred = predict_loader(model, test_loader)
print(f"\nResNet18 Test Acc: {accuracy_score(test_true, test_pred):.4f} | Macro F1: {f1_score(test_true, test_pred, average='macro'):.4f}")
print(classification_report(test_true, test_pred, target_names=class_names))
