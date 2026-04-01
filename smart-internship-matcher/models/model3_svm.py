"""
model3_svm.py
-------------
Model 3 — Support Vector Machine (SVM) Culture Classifier

Classifies a company's hiring culture as:
  "Competitive"  vs  "Work-Life Balance"

Trained on employee review text (TF-IDF vectorized).
Kernel: RBF (tuned via GridSearchCV).

Output: Culture label + confidence score.
"""

from __future__ import annotations
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.preprocessor import clean_text

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "reviews.csv")
MODEL_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "svm_culture_model.pkl")

CULTURE_LABELS = ["Competitive", "Work-Life Balance"]


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def train_svm(data_path: str = DATA_PATH, use_grid_search: bool = False) -> dict:
    """
    Trains an SVM pipeline (TF-IDF → SVC) on employee reviews.

    Parameters
    ----------
    data_path       : path to reviews.csv
    use_grid_search : if True, runs GridSearchCV (slower but optimal C & gamma)

    Returns evaluation metrics dict.
    """
    print("[Model 3 - SVM] Loading data...")
    df = pd.read_csv(data_path)
    df["review_clean"] = df["review"].apply(clean_text)

    X = df["review_clean"].values
    y = df["culture_label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"[Model 3 - SVM] Train: {len(X_train)}  |  Test: {len(X_test)}")

    # Build pipeline: TF-IDF → SVM
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,   # log(1+tf) → compresses high-freq terms
            min_df=2,
        )),
        ("svc", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,   # needed for predict_proba
            class_weight="balanced",
            random_state=42,
        )),
    ])

    if use_grid_search:
        print("[Model 3 - SVM] Running GridSearchCV (this may take a minute)...")
        param_grid = {
            "svc__C":     [0.1, 1, 10, 100],
            "svc__gamma": ["scale", "auto", 0.01, 0.1],
        }
        gs = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
        gs.fit(X_train, y_train)
        pipeline = gs.best_estimator_
        print(f"[Model 3 - SVM] Best params: {gs.best_params_}")
    else:
        pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"[Model 3 - SVM] Accuracy: {acc:.2%}")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred, labels=CULTURE_LABELS)
    print("Confusion Matrix:")
    print(f"  Labels: {CULTURE_LABELS}")
    print(cm)

    # Save
    joblib.dump(pipeline, MODEL_PATH)
    print(f"[Model 3 - SVM] Model saved → {MODEL_PATH}")

    return {
        "accuracy": acc,
        "report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": cm.tolist(),
    }


# ═══════════════════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════════════════

def _load_model() -> Pipeline:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"SVM model not found at {MODEL_PATH}. Run train_svm() first."
        )
    return joblib.load(MODEL_PATH)


def classify_culture(review_text: str) -> dict:
    """
    Classifies a block of employee review text as Competitive or Work-Life Balance.

    Parameters
    ----------
    review_text : str
        Raw employee review text (or concatenation of multiple reviews).

    Returns
    -------
    dict with:
        - culture_label     (str)  : "Competitive" | "Work-Life Balance"
        - confidence        (float): 0–1 probability of predicted label
        - label_probs       (dict) : {"Competitive": x, "Work-Life Balance": y}
        - emoji             (str)  : "🏆" | "☀️"
    """
    pipeline = _load_model()

    clean  = clean_text(review_text)
    label  = pipeline.predict([clean])[0]
    probas = pipeline.predict_proba([clean])[0]
    classes= pipeline.classes_

    label_probs = {cls: round(float(p), 4) for cls, p in zip(classes, probas)}
    confidence  = label_probs.get(label, 0.5)

    emoji = "🏆" if label == "Competitive" else "☀️"

    return {
        "culture_label": label,
        "confidence":    round(confidence, 4),
        "label_probs":   label_probs,
        "emoji":         emoji,
    }


def classify_culture_batch(reviews: list[str]) -> list[dict]:
    """Batch inference for multiple review texts."""
    return [classify_culture(r) for r in reviews]


# ═══════════════════════════════════════════════════════════════════════════
# QUICK TEST
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n── Model 3 (SVM) Training ────────────────────")
    train_svm(use_grid_search=False)

    print("\n── Model 3 (SVM) Inference Tests ─────────────")

    review_competitive = (
        "Extremely target-driven environment. Long hours are the norm. "
        "You must be the top performer to survive. Stack ranking is intense."
    )
    review_balance = (
        "Amazing work-life balance. Flexible remote work policy. "
        "Management genuinely cares about mental health. Great team culture."
    )

    for review in [review_competitive, review_balance]:
        res = classify_culture(review)
        print(f"\n  Review snippet : '{review[:60]}...'")
        print(f"  Culture Label  : {res['emoji']} {res['culture_label']}")
        print(f"  Confidence     : {res['confidence']:.0%}")
        print(f"  Probabilities  : {res['label_probs']}")
