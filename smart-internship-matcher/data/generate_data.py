"""
generate_data.py
----------------
Generates three synthetic CSV datasets:
  - students.csv    : historical student profiles with internship outcomes
  - internships.csv : job descriptions with company metadata
  - reviews.csv     : employee culture reviews per company
"""

import os
import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

# ── Output directory ────────────────────────────────────────────────────────
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Constants ───────────────────────────────────────────────────────────────
COMPANY_TYPES = ["Fintech", "HealthTech", "EdTech", "E-Commerce", "Cybersecurity", "AI/ML", "Cloud"]
CULTURE_LABELS = ["Competitive", "Work-Life Balance"]
UNIVERSITY_TIERS = ["Tier-1", "Tier-2", "Tier-3"]
SKILLS_POOL = [
    "Python", "Machine Learning", "Data Analysis", "SQL", "Deep Learning",
    "NLP", "Java", "React", "Node.js", "AWS", "Docker", "Kubernetes",
    "Statistics", "Tableau", "Power BI", "TensorFlow", "PyTorch",
    "Computer Vision", "REST APIs", "Git"
]
SALARY_RANGES = ["< ₹20k/month", "₹20k–₹35k/month", "₹35k–₹60k/month", "> ₹60k/month"]

# ── Helper: random skills list ───────────────────────────────────────────────
def rand_skills(n_min=3, n_max=8):
    return ", ".join(random.sample(SKILLS_POOL, random.randint(n_min, n_max)))

# ── Helper: GPA correlated with university tier ──────────────────────────────
def rand_gpa(tier):
    if tier == "Tier-1":
        return round(random.uniform(7.5, 9.8), 2)
    elif tier == "Tier-2":
        return round(random.uniform(6.5, 8.9), 2)
    else:
        return round(random.uniform(5.5, 8.0), 2)

# ═══════════════════════════════════════════════════════════════════════════
# 1.  STUDENTS DATASET
# ═══════════════════════════════════════════════════════════════════════════
def generate_students(n=500):
    records = []
    for i in range(n):
        tier = random.choice(UNIVERSITY_TIERS)
        gpa  = rand_gpa(tier)
        skills_list = random.sample(SKILLS_POOL, random.randint(3, 9))
        num_projects = random.randint(1, 8)
        intern_exp   = random.randint(0, 3)       # prior internships
        skills_count = len(skills_list)
        company_type = random.choice(COMPANY_TYPES)

        # Offer probability logic (rule-based ground truth)
        score = 0
        if tier == "Tier-1":      score += 30
        elif tier == "Tier-2":    score += 18
        else:                     score += 8
        score += min(gpa * 3, 30)
        score += min(num_projects * 3, 15)
        score += min(intern_exp * 5, 15)
        score += min(skills_count * 1.5, 10)
        noise = random.uniform(-10, 10)
        offer_prob = min(max((score + noise) / 100, 0.05), 0.97)

        got_offer = 1 if random.random() < offer_prob else 0

        # Salary (higher for Tier-1 + high GPA)
        if tier == "Tier-1" and gpa >= 8.5:
            salary = SALARY_RANGES[3]
        elif tier in ["Tier-1", "Tier-2"] and gpa >= 7.5:
            salary = SALARY_RANGES[2]
        elif gpa >= 6.5:
            salary = SALARY_RANGES[1]
        else:
            salary = SALARY_RANGES[0]

        records.append({
            "student_id":           f"STU{i:04d}",
            "university_tier":      tier,
            "gpa":                  gpa,
            "skills":               ", ".join(skills_list),
            "skills_count":         skills_count,
            "num_projects":         num_projects,
            "internship_experience": intern_exp,
            "company_type":         company_type,
            "got_offer":            got_offer,
            "offer_probability":    round(offer_prob, 3),
            "salary_range":         salary,
        })

    df = pd.DataFrame(records)
    path = os.path.join(OUT_DIR, "students.csv")
    df.to_csv(path, index=False)
    print(f"[✓] students.csv  →  {len(df)} rows  →  {path}")
    return df

# ═══════════════════════════════════════════════════════════════════════════
# 2.  INTERNSHIPS DATASET
# ═══════════════════════════════════════════════════════════════════════════
JD_TEMPLATES = {
    "Fintech": (
        "We are looking for a passionate {role} intern to join our Fintech team. "
        "You will work on payment gateway integration, fraud detection models, and "
        "financial data pipelines using Python, SQL, and machine learning. "
        "Strong analytical skills and understanding of banking APIs are a plus."
    ),
    "HealthTech": (
        "Join our HealthTech startup as a {role} intern. You will build predictive "
        "models for patient outcome analysis, work with HIPAA-compliant datasets, "
        "and develop dashboards for clinical teams. Experience with Python, "
        "TensorFlow, and data visualization is preferred."
    ),
    "EdTech": (
        "Exciting opportunity for a {role} intern at our EdTech platform. "
        "Help us build personalized learning recommendation systems, A/B test "
        "new features, and analyze student engagement data. Skills in Python, "
        "SQL, NLP, and Tableau are highly valued."
    ),
    "E-Commerce": (
        "We seek a {role} intern for our E-Commerce analytics team. You will "
        "work on demand forecasting, customer segmentation, and recommendation "
        "engines. Proficiency in Python, scikit-learn, and SQL is required. "
        "Experience with cloud platforms like AWS is a bonus."
    ),
    "Cybersecurity": (
        "Looking for a {role} intern with a passion for security. You will "
        "assist in vulnerability assessments, build anomaly detection models, "
        "and work on threat intelligence pipelines. Knowledge of Python, "
        "network protocols, and machine learning is essential."
    ),
    "AI/ML": (
        "Join our core AI/ML research team as a {role} intern. You will "
        "train and fine-tune deep learning models, work with large datasets, "
        "and publish internal research reports. Strong skills in PyTorch, "
        "TensorFlow, Python, and statistics are required."
    ),
    "Cloud": (
        "We are hiring a {role} intern to work on cloud infrastructure and "
        "DevOps pipelines. You will manage Kubernetes clusters, optimize "
        "CI/CD pipelines, and monitor cloud costs on AWS/GCP. Docker, "
        "Terraform, and Python scripting experience is required."
    ),
}

ROLES = ["Data Science", "Software Engineering", "ML Engineering", "Backend Development", "Analytics"]

def generate_internships(n=50):
    records = []
    for i in range(n):
        company_type = random.choice(COMPANY_TYPES)
        role = random.choice(ROLES)
        jd = JD_TEMPLATES[company_type].format(role=role)
        culture = random.choice(CULTURE_LABELS)
        stipend_idx = random.randint(0, 3)
        response_days = random.randint(5, 25)

        records.append({
            "internship_id":    f"INT{i:04d}",
            "company_name":     f"{company_type} Corp {i+1}",
            "company_type":     company_type,
            "role":             role,
            "job_description":  jd,
            "culture":          culture,
            "stipend_range":    SALARY_RANGES[stipend_idx],
            "response_days":    response_days,
            "required_skills":  rand_skills(4, 7),
        })

    df = pd.DataFrame(records)
    path = os.path.join(OUT_DIR, "internships.csv")
    df.to_csv(path, index=False)
    print(f"[✓] internships.csv  →  {len(df)} rows  →  {path}")
    return df

# ═══════════════════════════════════════════════════════════════════════════
# 3.  COMPANY REVIEWS DATASET (for SVM culture classifier)
# ═══════════════════════════════════════════════════════════════════════════
COMPETITIVE_REVIEWS = [
    "High pressure environment with unrealistic deadlines. Very target-driven.",
    "You need to be the best to survive here. Extremely competitive culture.",
    "Long hours are expected. Performance metrics are everything.",
    "Great for ambitious people. Stack ranking keeps everyone on their toes.",
    "Work hard, get rewarded. No room for mediocrity. Very fast paced.",
    "Intense culture, aggressive growth targets. You either thrive or leave.",
    "Leadership values output above all else. Burnout is common but the pay is great.",
    "Results-oriented to the extreme. Weekends are not always free.",
    "Sink or swim mentality. I learned a lot but it was exhausting.",
    "Highly meritocratic. Top performers get huge bonuses and promotions fast.",
]

BALANCE_REVIEWS = [
    "Excellent work-life balance. Flexible hours and remote-friendly culture.",
    "Management genuinely cares about employee well-being. Great mental health support.",
    "We finish by 6 PM and weekends are truly off. Highly recommended.",
    "Collaborative and inclusive environment. No toxic competition here.",
    "Supportive leadership and generous leave policy. Amazing place to grow.",
    "Family-friendly culture with great parental leave and flexible WFH policy.",
    "Low stress, high creativity. Team lunches and regular team-building events.",
    "Transparent management and open door policy. Feel valued every day.",
    "Great emphasis on learning and development without sacrificing personal time.",
    "Healthy boundaries respected. Overtime is rare and compensated fairly.",
]

def generate_reviews(n_per_label=200):
    records = []
    for _ in range(n_per_label):
        records.append({
            "review": random.choice(COMPETITIVE_REVIEWS) + " " +
                      random.choice(COMPETITIVE_REVIEWS[:5]),
            "culture_label": "Competitive"
        })
        records.append({
            "review": random.choice(BALANCE_REVIEWS) + " " +
                      random.choice(BALANCE_REVIEWS[:5]),
            "culture_label": "Work-Life Balance"
        })

    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    path = os.path.join(OUT_DIR, "reviews.csv")
    df.to_csv(path, index=False)
    print(f"[✓] reviews.csv  →  {len(df)} rows  →  {path}")
    return df
if __name__ == "__main__":
    generate_students(400)
generate_internships(50)
generate_reviews(200)
print("\n✅ All datasets generated in → data/\n")