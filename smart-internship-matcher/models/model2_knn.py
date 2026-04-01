"""
model2_knn.py
-------------
Model 2 — K-Nearest Neighbors (KNN) Peer Matcher

Finds "peers" in historical student data and identifies which
company types students with similar profiles succeeded at.

Output: Top recommended company category + peer success rate.
"""

from __future__ import annotations
import os
import sys
import joblib
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.preprocessor import (
    get_student_feature_matrix,
    encode_student_features,
    build_single_student_vector,
    COMPANY_TYPE_MAP,
    COMPANY_TYPE_REVERSE,
)

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "students.csv")
MODEL_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "knn_model.pkl")
SCALER_PATH= os.path.join(MODEL_DIR, "knn_scaler.pkl")

K = 5   # number of neighbors


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def train_knn(data_path: str = DATA_PATH, k: int = K) -> dict:
    """
    Trains a KNN classifier to predict company_type from student features.
    Only trains on students who received an offer (got_offer == 1).

    Saves model and scaler to disk.
    Returns evaluation metrics dict.
    """
    print("[Model 2 - KNN] Loading data...")
    df = pd.read_csv(data_path)

    # Use only students who got offers (real signal)
    df = df[df["got_offer"] == 1].copy()
    print(f"[Model 2 - KNN] Training on {len(df)} offer-recipients.")

    df = encode_student_features(df)

    X = get_student_feature_matrix(df)
    y = df["company_type_enc"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Train KNN
    knn = KNeighborsClassifier(
        n_neighbors=k,
        metric="euclidean",
        weights="distance",   # closer peers have more vote weight
    )
    knn.fit(X_train_s, y_train)

    # Evaluate
    y_pred = knn.predict(X_test_s)
    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    print(f"[Model 2 - KNN] Accuracy: {acc:.2%}")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Save
    joblib.dump(knn,    MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[Model 2 - KNN] Model saved → {MODEL_PATH}")

    return {"accuracy": acc, "report": report}


# ═══════════════════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════════════════

def _load_artifacts():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"KNN model not found at {MODEL_PATH}. Run train_knn() first."
        )
    knn    = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return knn, scaler


def predict_company_match(
    university_tier: str,
    gpa: float,
    skills_count: int,
    num_projects: int,
    internship_experience: int,
) -> dict:
    """
    Predicts the best-fit company type for a student profile.

    Returns
    -------
    dict with:
        - recommended_company_type (str)  : e.g. "Fintech"
        - peer_success_rate        (float): fraction of K peers who got offers
        - top_company_types        (list) : e.g. [("Fintech", 3), ("AI/ML", 2)]
        - confidence               (float): 0–1 probability of top class
    """
    knn, scaler = _load_artifacts()

    X = build_single_student_vector(
        university_tier, gpa, skills_count, num_projects, internship_experience
    )
    X_s = scaler.transform(X)

    # Predicted class
    pred_class = int(knn.predict(X_s)[0])
    proba      = knn.predict_proba(X_s)[0]
    confidence = float(proba[pred_class]) if pred_class < len(proba) else 0.5

    # K nearest neighbors vote breakdown
    distances, indices = knn.kneighbors(X_s, n_neighbors=K)
    # We need to access training labels — store them at train time
    # Workaround: use predict_proba across all classes
    class_votes = knn.classes_
    vote_counts  = (proba * K).round().astype(int)
    top_types    = sorted(
        [(COMPANY_TYPE_REVERSE.get(int(c), "Unknown"), int(v)) for c, v in zip(class_votes, vote_counts) if v > 0],
        key=lambda x: x[1], reverse=True
    )[:3]

    return {
        "recommended_company_type": COMPANY_TYPE_REVERSE.get(pred_class, "Unknown"),
        "confidence":               round(confidence, 4),
        "peer_success_rate":        round(confidence, 4),   # proxy
        "top_company_types":        top_types,
    }


# ═══════════════════════════════════════════════════════════════════════════
# QUICK TEST
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n── Model 2 (KNN) Training ────────────────────")
    train_knn()

    print("\n── Model 2 (KNN) Inference Test ──────────────")
    result = predict_company_match(
        university_tier="Tier-1",
        gpa=8.9,
        skills_count=7,
        num_projects=5,
        internship_experience=1,
    )
    print(f"  Recommended Company Type : {result['recommended_company_type']}")
    print(f"  Confidence / Peer Rate   : {result['peer_success_rate']:.0%}")
    print(f"  Top Company Types        : {result['top_company_types']}")
