# Imports libraries for tables, images, metrics, and PyTorch.
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Picks Apple Silicon GPU (mps) if available, otherwise uses CPU.
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Running on:", device)

# Maps each tumor folder name to an integer class ID.
labels_map = {
    "glioma_tumor": 0,
    "meningioma_tumor": 1,
    "no_tumor": 2,
    "pituitary_tumor": 3,
}
class_names = list(labels_map.keys())

# Resizes every scan to 128x128 and converts it into a normalized tensor.
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

# Wraps a split CSV so PyTorch can read one (image, label) pair at a time.
class BrainMRISet(Dataset):
    def __init__(self, csv_file):
        self.rows = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        return transform(img), labels_map[row["label"]]

# Creates batch loaders from your Phase 1 splits.
train_loader = DataLoader(BrainMRISet("outputs/train_split.csv"), batch_size=16, shuffle=True)
val_loader = DataLoader(BrainMRISet("outputs/val_split.csv"), batch_size=16)
test_loader = DataLoader(BrainMRISet("outputs/test_split.csv"), batch_size=16)

# Defines a compact CNN with 3 conv-pool blocks and a 4-class output layer.
class EasyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 4),
        )

    def forward(self, x):
        return self.fc(self.conv(x))

# Shared helper that runs inference on validation or test data without updating weights.
def predict_loader(model, loader):
    model.eval()
    preds, truths = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            preds.extend(outputs.argmax(dim=1).cpu().tolist())
            truths.extend(labels.tolist())
    return truths, preds

# Initializes model, loss function, and optimizer.
model = EasyCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Trains for 10 epochs and keeps the checkpoint with the best validation accuracy.
best_val_acc = 0.0
for epoch in range(1, 11):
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
    print(f"Epoch {epoch}/10 | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "saved_models/cnn_best.pth")

# Evaluates the saved best model on the unseen test split.
model.load_state_dict(torch.load("saved_models/cnn_best.pth", map_location=device))
test_true, test_pred = predict_loader(model, test_loader)
print(f"\nTest Acc: {accuracy_score(test_true, test_pred):.4f} | Macro F1: {f1_score(test_true, test_pred, average='macro'):.4f}")
print(classification_report(test_true, test_pred, target_names=class_names))
