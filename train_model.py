import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "outputs" / "cleaned_career_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODELS_DIR / "best_career_model.pkl"
MODEL_NAME_PATH = MODELS_DIR / "best_model_name.txt"
FEATURES_PATH = MODELS_DIR / "feature_columns.pkl"

if not DATA_PATH.exists():
    raise FileNotFoundError("Cleaned dataset not found. Run preprocessing.py first.")

df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]

target_col = "Career_Category"
exclude_cols = {target_col, "Role", "Suggested_Career_Path"}
feature_cols = [c for c in df.columns if c not in exclude_cols]

SKILL_LEVEL_MAP = {
    "not interested": 0,
    "poor": 1,
    "beginner": 2,
    "average": 3,
    "intermediate": 4,
    "excellent": 5,
    "professional": 6
}

def encode_features(dataframe, cols):
    encoded = pd.DataFrame(index=dataframe.index)
    for col in cols:
        series = dataframe[col].astype(str).str.strip().str.lower()
        mapped = series.map(SKILL_LEVEL_MAP)
        numeric_fallback = pd.to_numeric(dataframe[col], errors="coerce")
        encoded[col] = mapped.fillna(numeric_fallback).fillna(2.0).astype(float)
    return encoded

X = encode_features(df, feature_cols)
y = df[target_col].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=400,
        max_depth=20,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=4,
        random_state=42
    )
}

best_name = None
best_model = None
best_acc = -1.0

print("\n========== MODEL TRAINING RESULTS (8 IT FIELDS) ==========")
for name, clf in models.items():
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc * 100:.2f}%")
    if acc > best_acc:
        best_acc = acc
        best_name = name
        best_model = clf

print("\n========== BEST MODEL SELECTED ==========")
print("Selected Model:", best_name)
print(f"Test Accuracy: {best_acc * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, best_model.predict(X_test), zero_division=0))

joblib.dump(best_model, MODEL_PATH)
joblib.dump(feature_cols, FEATURES_PATH)
MODEL_NAME_PATH.write_text(best_name, encoding="utf-8")

print("Saved model to:", MODEL_PATH)