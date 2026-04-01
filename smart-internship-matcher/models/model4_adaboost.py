"""
model4_adaboost.py
------------------
Model 4 — AdaBoost Offer Probability & Salary Predictor

Two tasks:
  Task A — Regression  : Predict offer_probability (0–1 float)
  Task B — Classification: Predict salary_range category (0,1,2,3)

Base estimator: Decision Tree stumps (max_depth=1).
Features: university_tier, GPA, skills_count, num_projects, internship_experience.
"""

from __future__ import annotations
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, r2_score,
    accuracy_score, classification_report,
)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.preprocessor import (
    get_student_feature_matrix,
    encode_student_features,
    build_single_student_vector,
    SALARY_RANGE_REVERSE,
)

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH        = os.path.join(os.path.dirname(__file__), "..", "data", "students.csv")
MODEL_DIR        = os.path.dirname(os.path.abspath(__file__))
REGRESSOR_PATH   = os.path.join(MODEL_DIR, "adaboost_regressor.pkl")
CLASSIFIER_PATH  = os.path.join(MODEL_DIR, "adaboost_classifier.pkl")
SCALER_PATH      = os.path.join(MODEL_DIR, "adaboost_scaler.pkl")


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def train_adaboost(data_path: str = DATA_PATH) -> dict:
    """
    Trains:
      - AdaBoostRegressor  → predicts offer_probability
      - AdaBoostClassifier → predicts salary_range class

    Saves models and scaler to disk.
    """
    print("[Model 4 - AdaBoost] Loading data...")
    df = pd.read_csv(data_path)
    df = encode_student_features(df)

    X = get_student_feature_matrix(df)

    # ── Targets ─────────────────────────────────────────────────────────────
    y_prob   = df["offer_probability"].values.astype(float)
    y_salary = df["salary_range_enc"].values.astype(int)

    # ── Train-Test Split ─────────────────────────────────────────────────────
    X_train, X_test, yp_train, yp_test, ys_train, ys_test = train_test_split(
        X, y_prob, y_salary, test_size=0.2, random_state=42
    )

    # ── Scale ────────────────────────────────────────────────────────────────
    scaler   = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ── Task A: Offer Probability (Regression) ───────────────────────────────
    print("[Model 4 - AdaBoost] Training Regressor (offer probability)...")
    regressor = AdaBoostRegressor(
        estimator=DecisionTreeRegressor(max_depth=1),
        n_estimators=200,
        learning_rate=0.05,
        random_state=42,
    )
    regressor.fit(X_train_s, yp_train)

    yp_pred = regressor.predict(X_test_s)
    yp_pred = np.clip(yp_pred, 0.0, 1.0)
    mae     = mean_absolute_error(yp_test, yp_pred)
    r2      = r2_score(yp_test, yp_pred)
    print(f"  Regressor  →  MAE: {mae:.4f}  |  R²: {r2:.4f}")

    # ── Task B: Salary Range (Classification) ────────────────────────────────
    print("[Model 4 - AdaBoost] Training Classifier (salary range)...")
    classifier = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=200,
        learning_rate=0.1,
        random_state=42,
    )
    classifier.fit(X_train_s, ys_train)

    ys_pred = classifier.predict(X_test_s)
    acc     = accuracy_score(ys_test, ys_pred)
    print(f"  Classifier →  Accuracy: {acc:.2%}")
    print(classification_report(ys_test, ys_pred, zero_division=0))

    # ── Save ─────────────────────────────────────────────────────────────────
    joblib.dump(regressor,   REGRESSOR_PATH)
    joblib.dump(classifier,  CLASSIFIER_PATH)
    joblib.dump(scaler,      SCALER_PATH)
    print(f"[Model 4 - AdaBoost] Models saved → {MODEL_DIR}")

    return {
        "regressor": {"mae": mae, "r2": r2},
        "classifier": {"accuracy": acc},
    }


# ═══════════════════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════════════════

def _load_artifacts():
    for path in [REGRESSOR_PATH, CLASSIFIER_PATH, SCALER_PATH]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"AdaBoost artifact not found: {path}. Run train_adaboost() first."
            )
    return (
        joblib.load(REGRESSOR_PATH),
        joblib.load(CLASSIFIER_PATH),
        joblib.load(SCALER_PATH),
    )


def predict_offer(
    university_tier: str,
    gpa: float,
    skills_count: int,
    num_projects: int,
    internship_experience: int,
) -> dict:
    """
    Predicts offer probability and salary range for a student profile.

    Returns
    -------
    dict with:
        - offer_probability   (float): 0.0 – 1.0
        - offer_pct           (float): 0.0 – 100.0 percentage
        - salary_range        (str)  : e.g. "₹35k–₹60k/month"
        - salary_class        (int)  : 0–3
        - salary_probabilities(dict) : probability per salary class
        - strength            (str)  : "Strong" | "Moderate" | "Weak"
    """
    regressor, classifier, scaler = _load_artifacts()

    X = build_single_student_vector(
        university_tier, gpa, skills_count, num_projects, internship_experience
    )
    X_s = scaler.transform(X)

    # Task A
    offer_prob = float(np.clip(regressor.predict(X_s)[0], 0.0, 1.0))

    # Task B
    salary_class = int(classifier.predict(X_s)[0])
    salary_probas = classifier.predict_proba(X_s)[0]
    salary_label  = SALARY_RANGE_REVERSE.get(salary_class, "Unknown")
    salary_prob_dict = {
        SALARY_RANGE_REVERSE.get(i, f"Class {i}"): round(float(p), 4)
        for i, p in enumerate(salary_probas)
    }

    strength = (
        "Strong 💪"   if offer_prob >= 0.70 else
        "Moderate ✊" if offer_prob >= 0.45 else
        "Weak 🤞"
    )

    return {
        "offer_probability":    round(offer_prob, 4),
        "offer_pct":            round(offer_prob * 100, 2),
        "salary_range":         salary_label,
        "salary_class":         salary_class,
        "salary_probabilities": salary_prob_dict,
        "strength":             strength,
    }


def get_feature_importances() -> dict:
    """Returns AdaBoost feature importances from the regressor."""
    regressor, _, _ = _load_artifacts()
    feature_names = [
        "University Tier", "GPA", "Skills Count",
        "Num Projects", "Internship Experience"
    ]
    importances = regressor.feature_importances_
    return dict(sorted(
        zip(feature_names, [round(float(i), 4) for i in importances]),
        key=lambda x: x[1], reverse=True
    ))


# ═══════════════════════════════════════════════════════════════════════════
# QUICK TEST
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n── Model 4 (AdaBoost) Training ───────────────")
    metrics = train_adaboost()

    print("\n── Model 4 (AdaBoost) Inference Test ──────────")
    result = predict_offer(
        university_tier="Tier-1",
        gpa=8.9,
        skills_count=7,
        num_projects=5,
        internship_experience=1,
    )
    print(f"  Offer Probability : {result['offer_pct']}%")
    print(f"  Salary Range      : {result['salary_range']}")
    print(f"  Strength          : {result['strength']}")

    print("\n── Feature Importances ────────────────────────")
    for feat, imp in get_feature_importances().items():
        bar = "█" * int(imp * 30)
        print(f"  {feat:25s} {imp:.4f}  {bar}")
