"""
model1_sbert.py
---------------
Model 1 — Sentence-BERT Semantic Similarity

Encodes both the candidate's resume text and the job description
using `all-MiniLM-L6-v2` and computes cosine similarity.

Output: A 0–100% "Resume Match Score".

No training required — uses a pretrained transformer checkpoint.
"""

from __future__ import annotations
import numpy as np
from sentence_transformers import SentenceTransformer, util

# ── Load model once at module level (cached after first import) ──────────────
_MODEL_NAME = "all-MiniLM-L6-v2"
_sbert_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazy-loads the SBERT model to avoid startup delay."""
    global _sbert_model
    if _sbert_model is None:
        print(f"[Model 1] Loading Sentence-BERT: {_MODEL_NAME} ...")
        _sbert_model = SentenceTransformer(_MODEL_NAME)
        print("[Model 1] Model loaded ✓")
    return _sbert_model


# ═══════════════════════════════════════════════════════════════════════════
# CORE FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def compute_resume_match(resume_text: str, job_description: str) -> dict:
    """
    Computes semantic similarity between a resume and a job description.

    Parameters
    ----------
    resume_text : str
        The full resume text submitted by the candidate.
    job_description : str
        The full job description text from the internship listing.

    Returns
    -------
    dict with keys:
        - match_score  (float)  : 0.0 – 1.0  cosine similarity
        - match_pct    (float)  : 0.0 – 100.0 percentage
        - interpretation (str) : "Excellent" | "Good" | "Average" | "Weak"
    """
    if not resume_text.strip() or not job_description.strip():
        return {"match_score": 0.0, "match_pct": 0.0, "interpretation": "No text provided"}

    model = _get_model()

    # Encode both texts to dense embeddings
    embeddings = model.encode(
        [resume_text, job_description],
        convert_to_tensor=True,
        show_progress_bar=False,
    )

    resume_emb = embeddings[0]
    jd_emb     = embeddings[1]

    # Cosine similarity → scalar
    similarity = float(util.cos_sim(resume_emb, jd_emb).item())

    # Clamp to [0, 1]
    similarity = max(0.0, min(1.0, similarity))
    match_pct  = round(similarity * 100, 2)

    interpretation = _interpret_score(similarity)

    return {
        "match_score":     round(similarity, 4),
        "match_pct":       match_pct,
        "interpretation":  interpretation,
    }


def _interpret_score(score: float) -> str:
    if score >= 0.80:
        return "Excellent Match 🟢"
    elif score >= 0.60:
        return "Good Match 🟡"
    elif score >= 0.40:
        return "Average Match 🟠"
    else:
        return "Weak Match 🔴"


# ═══════════════════════════════════════════════════════════════════════════
# BATCH RANKING (rank all internships for a given resume)
# ═══════════════════════════════════════════════════════════════════════════

def rank_internships(resume_text: str, internships_df) -> list[dict]:
    """
    Ranks all internships by semantic match to the resume.

    Parameters
    ----------
    resume_text : str
        Candidate's resume text.
    internships_df : pd.DataFrame
        Must have columns: internship_id, company_name, role, job_description

    Returns
    -------
    List of dicts sorted by match_pct (descending).
    """
    model = _get_model()

    # Encode resume once
    resume_emb = model.encode(resume_text, convert_to_tensor=True, show_progress_bar=False)

    # Encode all JDs in a batch
    jd_texts = internships_df["job_description"].tolist()
    jd_embs  = model.encode(jd_texts, convert_to_tensor=True, show_progress_bar=False)

    # Cosine similarities (1 × N)
    sims = util.cos_sim(resume_emb, jd_embs)[0].cpu().numpy()

    results = []
    for idx, row in internships_df.iterrows():
        sim = float(sims[idx if idx < len(sims) else 0])
        sim = max(0.0, min(1.0, sim))
        results.append({
            "internship_id": row["internship_id"],
            "company_name":  row["company_name"],
            "company_type":  row["company_type"],
            "role":          row["role"],
            "match_pct":     round(sim * 100, 2),
            "interpretation": _interpret_score(sim),
            "response_days": row.get("response_days", "N/A"),
            "stipend_range": row.get("stipend_range", "N/A"),
        })

    results.sort(key=lambda x: x["match_pct"], reverse=True)
    return results


# ═══════════════════════════════════════════════════════════════════════════
# QUICK TEST
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    sample_resume = """
    B.Tech Computer Science, IIT Delhi (GPA: 8.9).
    Skills: Python, Machine Learning, TensorFlow, SQL, Data Analysis, NLP.
    Projects: Built a fraud detection model using XGBoost achieving 94% AUC.
    Internship: Data Science intern at Razorpay — worked on transaction risk scoring.
    """

    sample_jd = """
    We are looking for a Data Science intern to join our Fintech team.
    You will work on payment gateway fraud detection, financial data pipelines
    using Python, SQL, and machine learning. Experience with NLP is a plus.
    """

    result = compute_resume_match(sample_resume, sample_jd)
    print("\n── Model 1 (SBERT) Test ──────────────────────")
    print(f"  Match Score  : {result['match_pct']}%")
    print(f"  Interpretation : {result['interpretation']}")
