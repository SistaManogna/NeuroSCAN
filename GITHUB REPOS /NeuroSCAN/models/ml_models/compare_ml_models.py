# Imports tools for images, HOG features, tables, saving models, and ML algorithms.
import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

# Loads a split CSV and converts every MRI image into a HOG feature vector.
def get_hog_data(csv_path, size=(128, 128)):
    df = pd.read_csv(csv_path)
    X, y = [], []
    for _, row in df.iterrows():
        img = cv2.imread(row["path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        resized = cv2.resize(img, size)
        vec = hog(
            resized,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            feature_vector=True,
        )
        X.append(vec)
        y.append(row["label"])
    return np.array(X), np.array(y)

# Step 1: Extracts HOG features once for train and test splits.
print("Extracting HOG features...")
X_train, y_train_text = get_hog_data("outputs/train_split.csv")
X_test, y_test_text = get_hog_data("outputs/test_split.csv")

# Step 2: Encodes text labels (e.g., glioma_tumor) into numbers (0, 1, 2, 3) for XGBoost.
encoder = LabelEncoder()
y_train = encoder.fit_transform(y_train_text)
y_test = encoder.transform(y_test_text)
joblib.dump(encoder, "saved_models/label_encoder.pkl")

# Step 3: Defines all three traditional ML models using consistent random_state=42.
models = {
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, eval_metric="mlogloss", random_state=42, n_jobs=-1),
}

# Step 4: Trains each model, evaluates accuracy and macro F1, and saves it.
results = []
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    results.append({"Model": name, "Test Accuracy": round(acc, 4), "Macro F1": round(f1, 4)})

    print(f"=== {name} Report ===")
    print(classification_report(y_test, preds, target_names=encoder.classes_))

    save_name = name.lower().replace(" ", "_")
    joblib.dump(model, f"saved_models/{save_name}_hog.pkl")

# Step 5: Prints and saves the final Phase 2 comparison table.
summary = pd.DataFrame(results).sort_values(by="Macro F1", ascending=False)
print("\n=== Phase 2 ML Model Comparison ===")
print(summary.to_string(index=False))
summary.to_csv("outputs/phase2_ml_comparison.csv", index=False)
print("\nSaved models to saved_models/ and comparison to outputs/phase2_ml_comparison.csv")
