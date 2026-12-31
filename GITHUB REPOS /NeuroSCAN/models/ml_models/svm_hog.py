# Imports image, table, HOG feature, scaling, and SVM evaluation tools.
import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Loads a split CSV and converts each MRI into a HOG feature vector.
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

# Extracts features for train and test splits.
X_train, y_train = get_hog_data("outputs/train_split.csv")
X_test, y_test = get_hog_data("outputs/test_split.csv")

# Scales features and trains the SVM classifier.
model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, random_state=42))
model.fit(X_train, y_train)

# Prints test accuracy and per-class precision/recall/F1.
preds = model.predict(X_test)
print(f"SVM (HOG) Test Accuracy: {accuracy_score(y_test, preds):.4f}")
print(classification_report(y_test, preds))
