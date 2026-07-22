import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    f1_score,
    confusion_matrix
)


# ----------------------------
# Model Evaluation
# ----------------------------




print("Loading dataset...")

# Load dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "llm_features.csv")

df = pd.read_csv(DATA_PATH)

# -----------------------------
# Select Features and Target
# -----------------------------

X = df[
    [
        "brand",
        "categories",
        "price",
        "reviews.numHelpful",
        "Mentions_Delivery",
        "Mentions_Defect",
        "Mentions_Sizing",
        "Mentions_Appearance"
    ]
]

y = df["return"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

le_brand = LabelEncoder()
le_category = LabelEncoder()

X_train["brand"] = le_brand.fit_transform(X_train["brand"])
X_test["brand"] = le_brand.transform(X_test["brand"])

X_train["categories"] = le_category.fit_transform(X_train["categories"])
X_test["categories"] = le_category.transform(X_test["categories"])

negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

scale_pos_weight = negative / positive


# -----------------------------
# Train Model
# -----------------------------

print("Training XGBoost Model...")

model = XGBClassifier(
    random_state=42,
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight
)

model.fit(X_train, y_train)

# ----------------------------
# Model Evaluation
# ----------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nModel Evaluation")
print("-------------------------")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nConfusion Matrix")
print(cm)
# -----------------------------
# Save Model
# -----------------------------

MODEL_DIR = os.path.join(BASE_DIR, "models")

joblib.dump(model, os.path.join(MODEL_DIR, "xgb_return_predictor.pkl"))
joblib.dump(le_brand, os.path.join(MODEL_DIR, "le_brand.pkl"))
joblib.dump(le_category, os.path.join(MODEL_DIR, "le_category.pkl"))

print("Model Saved Successfully!")
print("Training Complete!")