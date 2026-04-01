"""
load_real_data.py
-----------------
Downloads and preprocesses REAL datasets from Kaggle for all 4 models.
Configured to use the LOCAL .kaggle folder in the project directory.
"""

import os
import sys
import json
import zipfile
import shutil
import subprocess
import numpy as np
import pandas as pd

# ── Root directory setup ─────────────────────────────────────────────────────
OUT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(OUT_DIR)
TEMP_DIR = os.path.join(OUT_DIR, "_kaggle_tmp")

# ── FORCED LOCAL KAGGLE CONFIG ───────────────────────────────────────────────
# This tells the Kaggle API to look in smart-internship-matcher/.kaggle/
LOCAL_KAGGLE_PATH = os.path.join(PROJECT_ROOT, ".kaggle")
os.environ['KAGGLE_CONFIG_DIR'] = LOCAL_KAGGLE_PATH

# ─────────────────────────────────────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────────────────────────────────────

def _run(cmd: str):
    """Run a shell command and print output."""
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed:\n{result.stderr}")
    return result.stdout

def _kaggle_download(dataset_slug: str, dest_dir: str):
    """Download a Kaggle dataset by slug into dest_dir."""
    os.makedirs(dest_dir, exist_ok=True)
    # The API will now automatically use the KAGGLE_CONFIG_DIR we set above
    _run(f'kaggle datasets download -d "{dataset_slug}" -p "{dest_dir}" --unzip')

def _check_kaggle():
    """Verify kaggle CLI is installed and credentials exist in local folder."""
    try:
        _run("kaggle --version")
    except Exception:
        print("\n❌  kaggle CLI not found. Install with:  pip install kaggle")
        sys.exit(1)

    json_path = os.path.join(LOCAL_KAGGLE_PATH, "kaggle.json")
    if not os.path.exists(json_path):
        print(f"\n❌  kaggle.json not found at: {json_path}")
        print("    Ensure you have created the .kaggle folder in your project root.")
        sys.exit(1)

    print(f"✓  Kaggle CLI found. Using config at: {LOCAL_KAGGLE_PATH}")

# ─────────────────────────────────────────────────────────────────────────────
# DATASET HELPERS (Mappings for placement, salary, etc.)
# ─────────────────────────────────────────────────────────────────────────────

SPECIALISATION_TO_DOMAIN = {
    "Mkt&HR": "E-Commerce", "Mkt&Fin": "Fintech", "Finance": "Fintech",
    "HR": "EdTech", "Marketing": "E-Commerce", "IT": "AI/ML", "Others": "Cloud",
}

def _degree_to_tier(degree_p: float) -> str:
    if degree_p >= 75: return "Tier-1"
    elif degree_p >= 60: return "Tier-2"
    else: return "Tier-3"

def _salary_to_range(salary) -> str:
    if pd.isna(salary): return "< ₹20k/month"
    monthly = float(salary) / 12
    if monthly < 20000: return "< ₹20k/month"
    elif monthly < 35000: return "₹20k–₹35k/month"
    elif monthly < 60000: return "₹35k–₹60k/month"
    else: return "> ₹60k/month"

def _offer_prob_from_profile(row: pd.Series) -> float:
    score = 0.0
    tier = row.get("university_tier", "Tier-3")
    score += {"Tier-1": 0.30, "Tier-2": 0.18, "Tier-3": 0.08}.get(tier, 0.08)
    score += min(row.get("gpa", 6.0) * 0.03, 0.30)
    if row.get("got_offer", 0) == 1: score = max(score, 0.55)
    score += np.random.uniform(-0.05, 0.05)
    return round(float(np.clip(score, 0.05, 0.97)), 3)

# ─────────────────────────────────────────────────────────────────────────────
# PROCESSING FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def process_placement_dataset(raw_dir: str) -> pd.DataFrame:
    candidates = [f for f in os.listdir(raw_dir) if f.endswith(".csv")]
    path = os.path.join(raw_dir, candidates[0])
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower().str.strip()

    records = []
    for i, row in df.iterrows():
        raw_deg = float(row.get("degree_p", 70.0))
        gpa = raw_deg / 10.0
        tier = _degree_to_tier(raw_deg)
        status = str(row.get("status", "Not Placed")).lower()
        got_offer = 1 if "placed" in status and "not" not in status else 0
        
        tmp = pd.Series({
            "student_id": f"REAL{i:05d}",
            "university_tier": tier,
            "gpa": round(gpa, 2),
            "skills_count": max(3, int(float(row.get("etest_p", 60))/10)),
            "num_projects": max(1, int(float(row.get("mba_p", 60))/15)),
            "internship_experience": 1 if str(row.get("workex", "No")) == "Yes" else 0,
            "got_offer": got_offer,
            "company_type": SPECIALISATION_TO_DOMAIN.get(row.get("specialisation"), "AI/ML"),
            "salary_range": _salary_to_range(row.get("salary"))
        })
        tmp["offer_probability"] = _offer_prob_from_profile(tmp)
        records.append(tmp)

    result = pd.DataFrame(records)
    result["skills"] = "Python, Machine Learning, SQL"
    result.to_csv(os.path.join(OUT_DIR, "students.csv"), index=False)
    print(f"  [✓] students.csv  →  {len(result)} rows")
    return result

def process_glassdoor_dataset(raw_dir: str) -> pd.DataFrame:
    path = os.path.join(raw_dir, os.listdir(raw_dir)[0])
    df = pd.read_csv(path, nrows=10000, low_memory=False, on_bad_lines="skip")
    df.columns = df.columns.str.lower().str.strip()
    
    records = []
    for _, row in df.iterrows():
        wlb = float(row.get("work_life_balance", 3))
        if wlb >= 4: label = "Work-Life Balance"
        elif wlb <= 2: label = "Competitive"
        else: continue
        
        text = (str(row.get("pros", "")) + " " + str(row.get("cons", ""))).strip()
        if len(text.split()) > 10:
            records.append({"review": text, "culture_label": label})
            
    result = pd.DataFrame(records).sample(frac=1).reset_index(drop=True)
    result.to_csv(os.path.join(OUT_DIR, "reviews.csv"), index=False)
    print(f"  [✓] reviews.csv  →  {len(result)} rows")
    return result

# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═" * 60)
    print("  Smart Internship Matcher — Real Data Loader")
    print(f"  Target Local Config: {LOCAL_KAGGLE_PATH}")
    print("═" * 60)

    _check_kaggle()
    os.makedirs(TEMP_DIR, exist_ok=True)

    try:
        # [1] Placement Data
        print("\n[1/2] Downloading Placement Data...")
        _kaggle_download("benroshan/factors-affecting-campus-placement", os.path.join(TEMP_DIR, "p"))
        process_placement_dataset(os.path.join(TEMP_DIR, "p"))

        # [2] Glassdoor Reviews
        print("\n[2/2] Downloading Glassdoor Reviews...")
        _kaggle_download("davidgauthier/glassdoor-job-reviews", os.path.join(TEMP_DIR, "g"))
        process_glassdoor_dataset(os.path.join(TEMP_DIR, "g"))

    finally:
        if os.path.exists(TEMP_DIR):
            shutil.rmtree(TEMP_DIR)
            print(f"\n  [~] Cleaned up temp dir.")

    print("\n✅ All datasets ready in data/")
    print("Next: python models/model4_adaboost.py && streamlit run app.py\n")

if __name__ == "__main__":
    main()