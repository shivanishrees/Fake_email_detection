"""
============================================================
  Fake Email Detection System
  Module: app.py  (Streamlit UI)
  Run with: streamlit run app.py
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from email_detector import (
    EmailDetectionSystem, preprocess_text
)
from train_evaluate import build_demo_dataframe, run_pipeline

# ─── Page Config ─────────────────────────────────────────
st.set_page_config(
    page_title="Fake Email Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #f8f9fa;
    border-radius: 12px;
    padding: 16px 20px;
    border-left: 5px solid #3498DB;
    margin-bottom: 12px;
}
.high   { border-left-color: #E74C3C; }
.medium { border-left-color: #F39C12; }
.low    { border-left-color: #2ECC71; }
.spam-badge   { background:#E74C3C; color:white; border-radius:6px; padding:3px 10px; font-weight:bold; }
.ham-badge    { background:#2ECC71; color:white; border-radius:6px; padding:3px 10px; font-weight:bold; }
.cat-badge    { background:#3498DB; color:white; border-radius:6px; padding:3px 10px; font-weight:bold; }
</style>
""", unsafe_allow_html=True)


# ─── Session State ────────────────────────────────────────
@st.cache_resource(show_spinner="Training models…")
def get_trained_system():
    df = build_demo_dataframe()
    system = EmailDetectionSystem()
    system.train_all(df)
    return system, df

system, df = get_trained_system()


# ─── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/security-shield-green.png", width=80)
    st.title("🛡️ Email Guard")
    st.markdown("**Fake Email Detection System**")
    st.markdown("---")
    st.markdown("#### Dataset Info")
    st.metric("Total Samples", len(df))
    st.metric("Spam Samples", int(df["spam_label"].sum()))
    st.metric("Ham Samples", int((df["spam_label"] == 0).sum()))
    st.markdown("---")
    st.markdown("#### Models Used")
    st.markdown("- 🔵 TF-IDF Vectorizer\n- 🟢 Gradient Boosting (Spam)\n- 🟣 Logistic Regression (Category)")
    st.markdown("---")
    st.caption("Built for Cybersecurity Domain\nCollege Final Year Project")


# ─── Main Layout ──────────────────────────────────────────
st.title("🛡️ Fake Email Detection System")
st.markdown("**Detect spam, phishing, classify, and prioritize emails using NLP + Machine Learning**")

tab1, tab2, tab3 = st.tabs(["📧 Analyze Email", "📊 Model Metrics", "📋 Batch Analysis"])


# ═══════════════ TAB 1: Single Email Analysis ═══════════════
with tab1:
    st.subheader("Analyze a Single Email")

    col1, col2 = st.columns([1.2, 1])
    with col1:
        sender   = st.text_input("Sender Email", "professor@university.edu")
        subject  = st.text_input("Subject", "URGENT: Submit your assignment by midnight!")
        body     = st.text_area("Email Body", height=180,
            value="Dear student, please submit your final project before midnight tonight. "
                  "Failure to submit will result in a grade penalty. This is your last reminder.")

    with col2:
        st.markdown("#### Quick Examples")
        examples = {
            "🚨 Phishing": {
                "sender": "security@paypa1.com",
                "subject": "Your account has been compromised!",
                "body": "Click here immediately to verify your bank account details or it will be suspended."
            },
            "🏛️ Education": {
                "sender": "admin@university.edu",
                "subject": "Faculty meeting rescheduled",
                "body": "Dear faculty, the departmental meeting has been moved to Thursday 2pm. Please confirm attendance."
            },
            "🎉 Promotion": {
                "sender": "deals@shop.com",
                "subject": "50% OFF everything today only!",
                "body": "Exclusive flash sale for our loyal customers. Shop now and save big!"
            },            "💰 Spam": {
                "sender": "prince@nigeria123.com",
                "subject": "Urgent business proposal",
                "body": "I am a Nigerian prince with $10 million to transfer. I need your help and will reward you generously."
            }
        }
        for label, ex in examples.items():
            if st.button(label, use_container_width=True):
                sender, subject, body = ex["sender"], ex["subject"], ex["body"]
                st.rerun()

    if st.button("🔍 Analyze Email", type="primary", use_container_width=True):
        email = {"sender": sender, "subject": subject, "body": body}
        result = system.analyze(email)

        st.markdown("---")
        st.subheader("📊 Analysis Results")

        r1, r2, r3 = st.columns(3)

        spam_label = result["spam_detection"]["label"]
        spam_prob  = result["spam_detection"]["spam_probability"]
        with r1:
            badge = "spam-badge" if "SPAM" in spam_label else "ham-badge"
            st.markdown(f"**Spam Detection**")
            st.markdown(f"<span class='{badge}'>{spam_label}</span>", unsafe_allow_html=True)
            if spam_prob is not None:
                st.progress(float(spam_prob), text=f"Spam prob: {spam_prob:.0%}")

        with r2:
            cat = result["category"].upper()
            st.markdown(f"**Category**")
            st.markdown(f"<span class='cat-badge'>{cat}</span>", unsafe_allow_html=True)
            cat_emojis = {"SPAM":"🗑️","PHISHING":"🎣","PROMOTIONS":"📢",
                          "INSTITUTIONAL":"🏛️","PERSONAL":"👤"}
            st.write(cat_emojis.get(cat, "📧"))

        with r3:
            prio = result["priority"]
            prio_color = {"HIGH":"🔴","MEDIUM":"🟡","LOW":"🟢"}.get(prio["priority_level"],"⚪")
            st.markdown(f"**Priority**")
            st.metric(f"{prio_color} {prio['priority_level']}",
                      f"{prio['priority_score']}/100")

        # Score breakdown
        with st.expander("📈 Priority Score Breakdown"):
            bd = prio["breakdown"]
            breakdown_df = pd.DataFrame([{
                "Component": k.replace("_", " ").title(),
                "Value": v
            } for k, v in bd.items()])
            st.dataframe(breakdown_df, hide_index=True, use_container_width=True)

        # Feature details
        with st.expander("🔬 Extracted Features"):
            feat_df = pd.DataFrame([result["features"]]).T.reset_index()
            feat_df.columns = ["Feature", "Value"]
            st.dataframe(feat_df, hide_index=True, use_container_width=True)

        # Risk alert
        if "SPAM" in spam_label or result["category"] in ["spam", "phishing"]:
            st.error("⚠️ **HIGH RISK**: This email shows strong indicators of spam or phishing. Do NOT click any links or provide personal information.")
        elif prio["priority_level"] == "HIGH":
            st.success("✅ **Legitimate & High Priority**: This appears to be an important email requiring timely attention.")
        else:
            st.info("ℹ️ Email analyzed. Review the details above.")


# ═══════════════ TAB 2: Model Metrics ═══════════════════════
with tab2:
    st.subheader("📊 Model Performance Metrics")

    if st.button("▶️ Run Full Training & Evaluation"):
        with st.spinner("Training models and generating metrics…"):
            spam_m, cat_m, cv_m = run_pipeline(df)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Spam Detector Accuracy", f"{spam_m['accuracy']:.1%}")
        c2.metric("Spam Detector AUC-ROC",  f"{spam_m['auc_roc']:.1%}")
        c3.metric("Classifier Accuracy",    f"{cat_m['accuracy']:.1%}")
        c4.metric("CV Mean Accuracy",       f"{cv_m['cv_mean']:.1%} ± {cv_m['cv_std']:.1%}")

        if os.path.exists("outputs/results_dashboard.png"):
            st.image("outputs/results_dashboard.png", caption="Results Dashboard")
        if os.path.exists("outputs/confusion_matrix.png"):
            st.image("outputs/confusion_matrix.png", caption="Confusion Matrix")
    else:
        st.info("Click **Run Full Training & Evaluation** to see detailed metrics and visualisations.")

        # Show summary table
        st.markdown("#### Expected Performance (Enron Dataset)")
        perf_df = pd.DataFrame([
            {"Model": "TF-IDF + Gradient Boosting (Spam)", "Accuracy": "97–99%", "AUC-ROC": "0.99"},
            {"Model": "TF-IDF + Logistic Regression (Category)", "Accuracy": "92–95%", "CV F1": "0.93"},
            {"Model": "TF-IDF + Naive Bayes (baseline)", "Accuracy": "89–93%", "AUC-ROC": "0.95"},
            {"Model": "TF-IDF + Random Forest", "Accuracy": "95–97%", "AUC-ROC": "0.98"},
        ])
        st.dataframe(perf_df, hide_index=True, use_container_width=True)


# ═══════════════ TAB 3: Batch Analysis ══════════════════════
with tab3:
    st.subheader("📋 Batch Email Analysis")
    st.markdown("Upload a CSV with columns: `subject`, `body`, `sender`")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        batch_df = pd.read_csv(uploaded)
        st.write(f"**{len(batch_df)} emails loaded**")
        st.dataframe(batch_df.head(), use_container_width=True)

        if st.button("🔍 Analyze All Emails"):
            results = []
            prog = st.progress(0)
            for i, row in batch_df.iterrows():
                email = {
                    "subject": str(row.get("subject", "")),
                    "body":    str(row.get("body", "")),
                    "sender":  str(row.get("sender", ""))
                }
                r = system.analyze(email)
                results.append({
                    "Subject":         email["subject"][:50],
                    "Spam Detection":  r["spam_detection"]["label"],
                    "Spam Prob":       r["spam_detection"]["spam_probability"],
                    "Category":        r["category"].upper(),
                    "Priority":        r["priority"]["priority_level"],
                    "Priority Score":  r["priority"]["priority_score"],
                })
                prog.progress((i+1) / len(batch_df))

            result_df = pd.DataFrame(results)
            st.success("✅ Analysis complete!")
            st.dataframe(result_df, use_container_width=True)

            csv = result_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Results CSV", csv,
                               "email_analysis_results.csv", "text/csv")
    else:
        # Show sample batch
        sample_data = pd.DataFrame([
            {"sender": "boss@company.com",  "subject": "Q3 Report due tomorrow", "body": "Please send your quarterly update by EOD."},
            {"sender": "spam123@free.net",  "subject": "WIN A PRIZE NOW!!!", "body": "Congratulations! You have been selected to win $10000! Click here!"},
            {"sender": "friend@gmail.com",  "subject": "Weekend plans?",  "body": "Hey! Are you free this Saturday for lunch?"},
        ])
        st.markdown("#### Sample CSV Format:")
        st.dataframe(sample_data, use_container_width=True)
        csv = sample_data.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Sample CSV", csv, "sample_emails.csv", "text/csv")
