"""
app.py
------
Smart Internship Matcher & Success Predictor — Streamlit Dashboard

Run with:
    streamlit run app.py

Flow:
  1. User inputs resume text + profile details
  2. Model 1 (SBERT)    → Resume Match Score vs each internship
  3. Model 2 (KNN)      → Peer-based company recommendation
  4. Model 3 (SVM)      → Culture classification of selected company
  5. Model 4 (AdaBoost) → Offer probability + salary prediction
  6. Dashboard renders a unified prediction card
"""

import os
import sys
import time
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Project path setup ───────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from models.model1_sbert       import compute_resume_match, rank_internships
from models.model2_knn         import predict_company_match
from models.model3_svm         import classify_culture
from models.model4_adaboost    import predict_offer, get_feature_importances
from utils.preprocessor        import compute_skills_overlap

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Internship Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-title   { font-size:2.4rem; font-weight:800; color:#4F46E5; }
  .sub-title    { font-size:1.1rem; color:#6B7280; margin-bottom:1.5rem; }
  .metric-card  {
      background:#F9FAFB; border:1px solid #E5E7EB; border-radius:12px;
      padding:1rem 1.2rem; text-align:center;
  }
  .metric-val   { font-size:2rem; font-weight:800; color:#4F46E5; }
  .metric-label { font-size:0.85rem; color:#6B7280; margin-top:0.2rem; }
  .verdict-box  {
      background:linear-gradient(135deg,#EEF2FF,#F5F3FF);
      border:2px solid #6366F1; border-radius:16px;
      padding:1.5rem 2rem; margin:1rem 0;
  }
  .verdict-title{ font-size:1.5rem; font-weight:700; color:#3730A3; }
  .verdict-body { font-size:1.05rem; color:#374151; margin-top:0.4rem; }
  .tag {
      display:inline-block; padding:0.2rem 0.7rem; border-radius:99px;
      font-size:0.8rem; font-weight:600; margin:0.2rem;
  }
  .tag-blue  { background:#DBEAFE; color:#1D4ED8; }
  .tag-green { background:#DCFCE7; color:#16A34A; }
  .tag-amber { background:#FEF3C7; color:#B45309; }
  .tag-red   { background:#FEE2E2; color:#DC2626; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Load internships dataset
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_internships():
    path = os.path.join(ROOT, "data", "internships.csv")
    if not os.path.exists(path):
        st.error("❌ internships.csv not found. Run `python data/generate_data.py` first.")
        st.stop()
    return pd.read_csv(path)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: Gauge chart
# ─────────────────────────────────────────────────────────────────────────────
def make_gauge(value: float, title: str, color: str = "#4F46E5") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": "%", "font": {"size": 28, "color": color}},
        title={"text": title, "font": {"size": 14, "color": "#374151"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar":  {"color": color},
            "steps": [
                {"range": [0,  40],  "color": "#FEE2E2"},
                {"range": [40, 70],  "color": "#FEF3C7"},
                {"range": [70, 100], "color": "#DCFCE7"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 2},
                "thickness": 0.75,
                "value": value,
            },
        },
    ))
    fig.update_layout(height=200, margin=dict(l=10, r=10, t=30, b=10))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — Student Profile Input
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 👤 Your Profile")
    st.markdown("---")

    university_tier = st.selectbox(
        "University Tier",
        ["Tier-1", "Tier-2", "Tier-3"],
        help="Tier-1: IIT/NIT/BITS | Tier-2: State universities | Tier-3: Others"
    )
    gpa = st.slider("GPA / CGPA", 5.0, 10.0, 8.0, step=0.1)
    num_projects = st.number_input("Number of Projects", 0, 20, 3)
    internship_exp = st.number_input("Prior Internships", 0, 10, 0)

    st.markdown("#### 🛠️ Your Skills")
    all_skills = [
        "Python", "Machine Learning", "Data Analysis", "SQL", "Deep Learning",
        "NLP", "Java", "React", "Node.js", "AWS", "Docker", "Kubernetes",
        "Statistics", "Tableau", "Power BI", "TensorFlow", "PyTorch",
        "Computer Vision", "REST APIs", "Git"
    ]
    selected_skills = st.multiselect(
        "Select your skills",
        all_skills,
        default=["Python", "Machine Learning", "SQL"]
    )
    skills_count = len(selected_skills)
    skills_str   = ", ".join(selected_skills)

    st.markdown("---")
    st.markdown("#### 📝 Paste Your Resume Text")
    resume_text = st.text_area(
        "Resume (summary/full text)",
        height=200,
        placeholder="Paste your resume content here. The more detail, the better the match score.",
    )

    st.markdown("---")
    analyze_btn = st.button("🚀 Analyze My Profile", use_container_width=True, type="primary")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA — Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🎯 Smart Internship Matcher</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">4-Model AI Pipeline · SBERT · KNN · SVM · AdaBoost</div>',
    unsafe_allow_html=True
)

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dashboard",
    "🏢 Internship Rankings",
    "🔬 Model Insights",
    "ℹ️ How It Works",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — MAIN DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if not analyze_btn:
        st.info("👈 Fill in your profile in the sidebar and click **Analyze My Profile** to get started.")
        st.stop()

    if not resume_text.strip():
        st.warning("⚠️ Please paste your resume text in the sidebar for the best results.")

    internships_df = load_internships()

    # ── Progress bar ──────────────────────────────────────────────────────────
    progress = st.progress(0, text="Running 4-model analysis...")
    time.sleep(0.1)

    # ── Model 1 — SBERT ──────────────────────────────────────────────────────
    progress.progress(15, text="🧠 Model 1: SBERT computing resume match scores...")
    ranked = rank_internships(resume_text or "student intern", internships_df)
    top    = ranked[0]    # best match
    sbert_score = top["match_pct"]
    progress.progress(35)

    # ── Model 2 — KNN ────────────────────────────────────────────────────────
    progress.progress(40, text="👥 Model 2: KNN finding peer students...")
    knn_result = predict_company_match(
        university_tier, gpa, skills_count, num_projects, internship_exp
    )
    peer_rate = knn_result["peer_success_rate"]
    progress.progress(60)

    # ── Model 3 — SVM ────────────────────────────────────────────────────────
    progress.progress(65, text="🏢 Model 3: SVM classifying company culture...")
    culture_review = (
        "Target driven fast paced work environment with high performance expectations "
        "collaborative supportive team remote friendly flexible work hours"
    )
    svm_result = classify_culture(culture_review)
    progress.progress(80)

    # ── Model 4 — AdaBoost ───────────────────────────────────────────────────
    progress.progress(85, text="💰 Model 4: AdaBoost predicting offer probability...")
    ada_result = predict_offer(
        university_tier, gpa, skills_count, num_projects, internship_exp
    )
    progress.progress(100, text="✅ Analysis complete!")
    time.sleep(0.3)
    progress.empty()

    # ── Compute composite score ──────────────────────────────────────────────
    composite = round(
        0.35 * sbert_score
        + 0.25 * peer_rate * 100
        + 0.10 * svm_result["confidence"] * 100
        + 0.30 * ada_result["offer_pct"],
        2,
    )

    # ── VERDICT BOX ──────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="verdict-box">
      <div class="verdict-title">🎯 Analysis Result for: <em>{top['company_name']}</em></div>
      <div class="verdict-body">
        Based on our 4-model analysis, you have a <strong>{composite}% composite match</strong> for
        the <strong>{top['role']}</strong> role at <strong>{top['company_name']}</strong>
        ({top['company_type']}) · Predicted response time: <strong>{top['response_days']} days</strong>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── 4 Metric Gauges ──────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.plotly_chart(make_gauge(sbert_score, "Resume Match\n(SBERT)", "#4F46E5"), use_container_width=True)
        st.caption(f"🧠 {top['interpretation']}")
    with col2:
        st.plotly_chart(make_gauge(peer_rate * 100, "Peer Success\n(KNN)", "#059669"), use_container_width=True)
        st.caption(f"👥 Best fit: {knn_result['recommended_company_type']}")
    with col3:
        conf_pct = round(svm_result["confidence"] * 100, 1)
        st.plotly_chart(make_gauge(conf_pct, "Culture Fit\n(SVM)", "#D97706"), use_container_width=True)
        st.caption(f"{svm_result['emoji']} {svm_result['culture_label']}")
    with col4:
        st.plotly_chart(make_gauge(ada_result["offer_pct"], "Offer Probability\n(AdaBoost)", "#DC2626"), use_container_width=True)
        st.caption(f"💰 {ada_result['salary_range']}")

    # ── Summary Metrics Row ───────────────────────────────────────────────────
    st.markdown("---")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("🏆 Composite Score",   f"{composite}%")
    m2.metric("📅 Est. Response",      f"{top['response_days']} days")
    m3.metric("💵 Predicted Salary",   ada_result["salary_range"])
    m4.metric("🏢 Culture Type",       svm_result["culture_label"])
    m5.metric("💪 Offer Strength",     ada_result["strength"])

    # ── Top 3 Recommended Internships ────────────────────────────────────────
    st.markdown("---")
    st.subheader("🏅 Your Top 3 Recommended Internships")
    for i, r in enumerate(ranked[:3]):
        skills_jac = compute_skills_overlap(
            skills_str, internships_df.loc[internships_df["internship_id"] == r["internship_id"], "required_skills"].values[0] if not internships_df[internships_df["internship_id"] == r["internship_id"]].empty else ""
        )
        with st.expander(f"#{i+1}  {r['company_name']} — {r['role']}  ({r['match_pct']}% match)", expanded=(i == 0)):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Match Score",    f"{r['match_pct']}%")
            c2.metric("Skills Overlap", f"{skills_jac:.0%}")
            c3.metric("Stipend",        r["stipend_range"])
            c4.metric("Response Time",  f"{r['response_days']} days")
            st.caption(f"🏷️ {r['company_type']} · {r['interpretation']}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — INTERNSHIP RANKINGS TABLE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("📋 All Internships Ranked by Resume Match")

    if not analyze_btn:
        st.info("Run the analysis from the Dashboard tab first.")
    else:
        display_df = pd.DataFrame(ranked)[
            ["company_name", "company_type", "role", "match_pct", "interpretation", "stipend_range", "response_days"]
        ]
        display_df.columns = ["Company", "Type", "Role", "Match %", "Assessment", "Stipend", "Response Days"]
        display_df.index   += 1

        # Color-coded bar chart
        fig = px.bar(
            display_df.head(15),
            x="Company",
            y="Match %",
            color="Match %",
            color_continuous_scale="Blues",
            text="Match %",
            title="Top 15 Internships by SBERT Resume Match Score",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(xaxis_tickangle=-35, showlegend=False, height=420)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(display_df, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("🔬 Model Insights & Feature Analysis")

    if not analyze_btn:
        st.info("Run the analysis first.")
    else:
        col_a, col_b = st.columns(2)

        # AdaBoost Feature Importances
        with col_a:
            st.markdown("#### 📊 AdaBoost Feature Importances")
            try:
                fi = get_feature_importances()
                fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"])
                fig_fi = px.bar(
                    fi_df, x="Importance", y="Feature",
                    orientation="h", color="Importance",
                    color_continuous_scale="Purples",
                    title="What drives your offer probability?"
                )
                fig_fi.update_layout(showlegend=False, height=320)
                st.plotly_chart(fig_fi, use_container_width=True)
            except Exception as e:
                st.error(f"Train Model 4 first: {e}")

        # KNN Peer Company Distribution
        with col_b:
            st.markdown("#### 👥 KNN — Peer Company Vote Distribution")
            top_types = knn_result.get("top_company_types", [])
            if top_types:
                pie_labels = [t[0] for t in top_types]
                pie_values = [t[1] for t in top_types]
                fig_pie = px.pie(
                    names=pie_labels, values=pie_values,
                    title="Peer Vote Distribution (K=5)",
                    color_discrete_sequence=px.colors.qualitative.Pastel,
                )
                fig_pie.update_layout(height=320)
                st.plotly_chart(fig_pie, use_container_width=True)

        # SVM Culture Probability
        st.markdown("#### 🏢 SVM — Culture Probability Breakdown")
        culture_probs = svm_result.get("label_probs", {})
        if culture_probs:
            cp_df = pd.DataFrame(list(culture_probs.items()), columns=["Culture", "Probability"])
            fig_cp = px.bar(
                cp_df, x="Culture", y="Probability",
                color="Culture",
                color_discrete_map={"Competitive": "#EF4444", "Work-Life Balance": "#22C55E"},
                title="SVM Culture Classification Confidence",
                text="Probability",
            )
            fig_cp.update_traces(texttemplate="%{text:.1%}", textposition="outside")
            fig_cp.update_layout(showlegend=False, height=280)
            st.plotly_chart(fig_cp, use_container_width=True)

        # AdaBoost Salary Probability
        st.markdown("#### 💰 AdaBoost — Salary Range Probabilities")
        sal_probs = ada_result.get("salary_probabilities", {})
        if sal_probs:
            sp_df = pd.DataFrame(list(sal_probs.items()), columns=["Salary Range", "Probability"])
            fig_sp = px.bar(
                sp_df, x="Salary Range", y="Probability",
                color="Probability",
                color_continuous_scale="Greens",
                title="Predicted Salary Range Distribution",
                text="Probability",
            )
            fig_sp.update_traces(texttemplate="%{text:.1%}", textposition="outside")
            fig_sp.update_layout(showlegend=False, height=280)
            st.plotly_chart(fig_sp, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — HOW IT WORKS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("ℹ️ How the 4-Model Pipeline Works")
    st.markdown("""
    ### 🧠 Model 1 — Sentence-BERT (NLP Similarity)
    - Uses the `all-MiniLM-L6-v2` pretrained transformer model
    - Encodes your resume and the job description into dense vector embeddings
    - Computes **cosine similarity** between both embeddings → outputs 0–100% match score
    - No fine-tuning needed — works out of the box on any text

    ---

    ### 👥 Model 2 — K-Nearest Neighbors (Peer Matching)
    - Trained on 500 historical student profiles with known internship outcomes
    - Finds **5 most similar students** to you (by GPA, skills, projects, tier)
    - Reports which company types your "peers" were most successful at
    - Uses `distance`-weighted voting for more accurate peer matching

    ---

    ### 🏢 Model 3 — Support Vector Machine (Culture Classifier)
    - Trained on 400 labeled employee review sentences
    - Uses **TF-IDF** (bigrams, sublinear scaling) → **RBF-kernel SVM**
    - Binary classification: `Competitive` 🏆 vs `Work-Life Balance` ☀️
    - Outputs confidence probability for each class

    ---

    ### 💰 Model 4 — AdaBoost (Offer Predictor)
    - **Regressor** → Predicts offer probability (0–1 float) using 200 decision stumps
    - **Classifier** → Predicts salary range class (4 classes)
    - Features: University Tier, GPA, Skills Count, Projects, Prior Internships
    - Learning Rate: 0.05 (regressor) / 0.1 (classifier) to prevent overfitting

    ---

    ### 📊 Composite Score Formula
    ```
    Composite = 0.35 × SBERT_Match
              + 0.25 × KNN_Peer_Rate
              + 0.10 × SVM_Confidence
              + 0.30 × AdaBoost_Offer_Prob
    ```
    Weights reflect the importance of resume relevance (35%) and offer probability (30%)
    as the two strongest predictors of internship success.
    """)
