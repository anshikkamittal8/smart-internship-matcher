"""
preprocessor.py
---------------
Shared utilities for text cleaning and feature engineering
used across all four models.
"""

import re
import string
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ═══════════════════════════════════════════════════════════════════════════
# TEXT CLEANING
# ═══════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """
    Lowercases, removes punctuation/extra whitespace.
    Used before TF-IDF (Model 3) and SBERT (Model 1).
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # remove URLs
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_resume(resume_text: str) -> str:
    """
    Slightly less aggressive cleaning for resumes —
    preserves skill names like 'C++', 'Node.js' etc.
    """
    if not isinstance(resume_text, str):
        return ""
    resume_text = re.sub(r"http\S+|www\S+", "", resume_text)
    resume_text = re.sub(r"\s+", " ", resume_text).strip()
    return resume_text


# ═══════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING (for Model 2 - KNN & Model 4 - AdaBoost)
# ═══════════════════════════════════════════════════════════════════════════

UNIVERSITY_TIER_MAP = {"Tier-1": 3, "Tier-2": 2, "Tier-3": 1}

SALARY_RANGE_MAP = {
    "< ₹20k/month":      0,
    "₹20k–₹35k/month":  1,
    "₹35k–₹60k/month":  2,
    "> ₹60k/month":      3,
}

COMPANY_TYPE_MAP = {
    "Fintech": 0, "HealthTech": 1, "EdTech": 2,
    "E-Commerce": 3, "Cybersecurity": 4, "AI/ML": 5, "Cloud": 6
}


def encode_student_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodes a student DataFrame into numeric features for ML models.

    Input columns expected:
        university_tier, gpa, skills_count, num_projects,
        internship_experience, company_type (optional)

    Returns a new DataFrame with encoded numeric columns.
    """
    df = df.copy()

    # University tier → ordinal integer
    df["university_tier_enc"] = (
        df["university_tier"].map(UNIVERSITY_TIER_MAP).fillna(1).astype(int)
    )

    # Company type → label integer (used by KNN as target)
    if "company_type" in df.columns:
        df["company_type_enc"] = (
            df["company_type"].map(COMPANY_TYPE_MAP).fillna(0).astype(int)
        )

    # Salary range → ordinal integer (used by AdaBoost)
    if "salary_range" in df.columns:
        df["salary_range_enc"] = (
            df["salary_range"].map(SALARY_RANGE_MAP).fillna(0).astype(int)
        )

    return df


def get_student_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Returns the numeric feature matrix for KNN / AdaBoost training.
    Columns: [university_tier_enc, gpa, skills_count, num_projects,
              internship_experience]
    """
    df = encode_student_features(df)
    feature_cols = [
        "university_tier_enc",
        "gpa",
        "skills_count",
        "num_projects",
        "internship_experience",
    ]
    return df[feature_cols].values.astype(float)


def build_single_student_vector(
    university_tier: str,
    gpa: float,
    skills_count: int,
    num_projects: int,
    internship_experience: int,
) -> np.ndarray:
    """
    Builds a single-row feature vector from user input for inference.
    Returns shape (1, 5).
    """
    tier_enc = UNIVERSITY_TIER_MAP.get(university_tier, 1)
    return np.array([[tier_enc, gpa, skills_count, num_projects, internship_experience]], dtype=float)


def scale_features(X_train: np.ndarray, X_test: np.ndarray = None):
    """
    Fits StandardScaler on X_train and transforms both splits.
    Returns (scaler, X_train_scaled, X_test_scaled or None).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test) if X_test is not None else None
    return scaler, X_train_scaled, X_test_scaled


# ═══════════════════════════════════════════════════════════════════════════
# SKILLS OVERLAP UTILITY
# ═══════════════════════════════════════════════════════════════════════════

def compute_skills_overlap(resume_skills: str, jd_required_skills: str) -> float:
    """
    Computes Jaccard similarity between two comma-separated skill strings.
    Returns a 0–1 float.
    """
    def parse(s):
        return set(skill.strip().lower() for skill in s.split(",") if skill.strip())

    set_a = parse(resume_skills)
    set_b = parse(jd_required_skills)
    if not set_a and not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


SALARY_RANGE_REVERSE = {v: k for k, v in SALARY_RANGE_MAP.items()}
COMPANY_TYPE_REVERSE  = {v: k for k, v in COMPANY_TYPE_MAP.items()}