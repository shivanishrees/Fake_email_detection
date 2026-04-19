"""
============================================================
  Fake Email Detection System
  Module: train_evaluate.py
  Description: Dataset loading, training, evaluation & metrics.
               Supports Enron dataset + built-in synthetic demo.
============================================================

DATASET OPTIONS
───────────────
1. Enron Spam Dataset (recommended)
   Download: https://www.cs.cmu.edu/~./enron/
   Or Kaggle: https://www.kaggle.com/datasets/wcukierski/enron-email-dataset
   After download: set DATASET_PATH below.

2. SpamAssassin Public Corpus
   https://spamassassin.apache.org/old/publiccorpus/

3. SMS Spam Collection (simpler)
   https://archive.ics.uci.edu/dataset/228/sms+spam+collection
   CSV format: label (ham/spam), text

4. Hugging Face Hub
   from datasets import load_dataset
   ds = load_dataset("TrainingDataPro/email-spam-classification")
============================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, ConfusionMatrixDisplay
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os, sys

# Make sure sibling module is importable
sys.path.insert(0, os.path.dirname(__file__))
from email_detector import (
    EmailDetectionSystem, SpamDetector, EmailClassifier,
    PriorityEngine, preprocess_text
)

# ─── Configuration ───────────────────────────────────────
DATASET_PATH = None        # Set to your Enron CSV path, or None for demo
OUTPUT_DIR   = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ─────────────────────────────────────────────────────────


# ─────────────────────────────────────────────
#  SYNTHETIC DEMO DATASET
# ─────────────────────────────────────────────

DEMO_SAMPLES = [
    # (sender, subject, body, spam_label, category)
    ("hr@company.com", "Meeting tomorrow", "Meeting tomorrow at 10am regarding the quarterly report", 0, "education"),
    ("security@verify-paypa1.com", "URGENT", "Your account has been compromised! Click here now!", 1, "phishing"),
    ("friend@gmail.com", "Lunch?", "Hi John, are you free for lunch on Friday?", 0, "personal"),
    ("winner@lottery.com", "Congratulations", "You have won a $1000 prize. Claim now!", 1, "spam"),
    ("professor@university.edu", "Assignment", "Please submit your assignment by Friday 5pm deadline", 0, "education"),
    ("deals@store.com", "Sale", "50% OFF sale ends tonight – shop now!", 0, "promotions"),
    ("bank@security-check.com", "Verify Account", "Verify your bank account immediately or it will be suspended", 1, "phishing"),
    ("mom@gmail.com", "Checking in", "Hey, just checking in! How was your weekend?", 0, "personal"),
    ("freebie@iphones.com", "Free iPhone", "Free iPhone! Limited offer – click to claim your prize!", 1, "spam"),
    ("admin@it-support.com", "Password Update", "Action required: Update your password in the next 24 hours", 1, "phishing"),
    ("manager@work.com", "Team standup", "Team standup at 3pm, please confirm attendance", 0, "education"),
    ("shipping@ups.com", "Order Update", "Your order has been shipped. Track here.", 0, "promotions"),
    ("workfromhome@easy-money.com", "Earn Money", "EARN $5000/week from home! No experience needed!", 1, "spam"),
    ("director@company.com", "Performance Review", "Annual performance review scheduled for next Monday", 0, "education"),
    ("lawyer@inheritance.net", "Inheritance", "Dear friend, I have millions in inheritance to share with you", 1, "spam"),
    ("colleague@work.com", "Review request", "Can you review my draft report before tomorrow?", 0, "personal"),
    ("marketing@fashion.com", "Flash sale", "70% off all items today only!", 0, "promotions"),
    ("prince@nigeria.com", "Business proposal", "Nigerian prince needs your help to transfer $10 million", 1, "spam"),
    ("registrar@university.edu", "Registration", "Reminder: Semester registration closes next week", 0, "education"),
    ("service@paypal.com", "Account Check", "Your PayPal account needs verification – login now", 1, "phishing"),
    ("buddy@gmail.com", "Coffee?", "Coffee catch up this weekend?", 0, "personal"),
    ("pharmacy@online-meds.com", "Cheap Meds", "Buy cheap medications online no prescription needed", 1, "spam"),
    ("dean@university.edu", "Faculty Meeting", "Faculty meeting rescheduled to Thursday 2pm", 0, "education"),
    ("alert@bank-security.com", "Unusual Activity", "We noticed unusual activity on your account", 1, "phishing"),
    ("newsletter@shop.com", "New Arrivals", "New arrivals in our store – check them out!", 0, "promotions"),
    ("billing@service-provider.com", "Credit Card Charge", "Dear valued customer, your credit card has been charged", 1, "phishing"),
    ("secretary@department.edu", "Meeting Minutes", "Please find attached the minutes from yesterday's meeting", 0, "education"),
    ("promo@service.com", "Exclusive Deal", "Exclusive deal just for you: Subscribe and save!", 0, "promotions"),
    ("sister@gmail.com", "Miss you", "Miss you! Let's catch up soon", 0, "personal"),
    ("security@id-verify.com", "SSN Verification", "Send us your SSN to verify your identity immediately", 1, "phishing"),
    # Additional Education samples
    ("lecturer@college.edu", "Room Change", "The lecture on machine learning has been moved to Room 402", 0, "education"),
    ("office@university.edu", "Syllabus", "Please find the syllabus for the upcoming semester attached", 0, "education"),
    ("admissions@university.edu", "Accepted", "Your application to the computer science program has been accepted", 0, "education"),
    ("library@university.edu", "Book Return", "Library books are due for return by the end of the week", 0, "education"),
    ("grants@scholarship.org", "Opportunities", "Scholarship opportunities for international students", 0, "education"),
    ("exams@university.edu", "Schedule", "Final exams schedule for the spring semester", 0, "education"),
    # Additional Promotional samples
    ("sale@blackfriday.com", "Deals", "Black Friday deals starting now! Up to 80% discount", 0, "promotions"),
    ("info@fashion-brand.com", "Summer Collection", "Don't miss out on our summer collection launch", 0, "promotions"),
    ("billing@premium-service.com", "Upgrade", "Upgrade your subscription for premium features", 0, "promotions"),
    ("marketing@discount.com", "Coupon", "Your coupon code for 20% off is WELCOME20", 0, "promotions"),
    ("support@e-commerce.com", "Free Shipping", "Limited time offer: Free shipping on all orders", 0, "promotions"),
    # Additional Spam/Phishing samples
    ("king@remote-island.com", "Inheritance", "Claim your inheritance from the late king of a remote island", 1, "spam"),
    ("invest@crypto-rich.com", "Investment", "Get rich quick with this new cryptocurrency investment!", 1, "spam"),
    ("admin@bank-login.com", "Suspicious login", "Suspicious login attempt from Russia. Change your password.", 1, "phishing"),
    ("tax@refund-gov.com", "Tax Refund", "Urgent: Your tax refund is waiting for you. Click here.", 1, "phishing"),
    ("travel@win-a-cruise.com", "Win a cruise", "Win a free cruise to the Bahamas! Enter your details.", 1, "spam"),
] * 8   # replicate


def build_demo_dataframe() -> pd.DataFrame:
    """Build synthetic demo dataset."""
    df = pd.DataFrame(DEMO_SAMPLES, columns=["sender", "subject", "body", "spam_label", "category_label"])
    # Combine for training
    df["text"] = "SENDER: " + df["sender"] + " SUBJECT: " + df["subject"] + " BODY: " + df["body"]
    # Add small noise to text
    df["text"] = df["text"].apply(
        lambda t: t + " " + np.random.choice(["!", "please", "today", "now", "", "urgent", "info"], p=[0.1,0.1,0.1,0.1,0.4,0.1,0.1])
    )
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def load_enron_dataset(path: str) -> pd.DataFrame:
    """
    Load Enron-style CSV.
    Expected columns: Message (or text) + Spam (0/1) or label (ham/spam)
    """
    df = pd.read_csv(path, encoding="latin-1")

    # Normalise column names
    df.columns = [c.lower().strip() for c in df.columns]
    text_col  = next((c for c in df.columns if "message" in c or "text" in c or "body" in c), None)
    label_col = next((c for c in df.columns if "spam" in c or "label" in c or "category" in c), None)

    assert text_col and label_col, "Could not detect text/label columns."

    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "spam_label"})
    df["spam_label"] = df["spam_label"].apply(
        lambda x: 1 if str(x).lower() in ("spam", "1", "true") else 0
    )
    # Rule-based category labels for multi-class demo
    df["category_label"] = df["text"].apply(_rule_category)
    return df.dropna().reset_index(drop=True)


def _rule_category(text: str) -> str:
    t = str(text).lower()
    if any(w in t for w in ["prize", "won", "free", "earn money", "nigerian", "million", "inheritance"]):
        return "spam"
    if any(w in t for w in ["verify", "account", "password", "bank", "credit", "login", "compromised", "ssn"]):
        return "phishing"
    if any(w in t for w in ["sale", "offer", "discount", "subscribe", "deal", "coupon", "shop", "off"]):
        return "promotions"
    if any(w in t for w in ["meeting", "report", "deadline", "department", "faculty", "semester", "assignment", "university", "lecture", "syllabus", "student", "exam", "scholarship"]):
        return "education"
    return "personal"


# ─────────────────────────────────────────────
#  TRAINING & EVALUATION
# ─────────────────────────────────────────────

def run_pipeline(df: pd.DataFrame):
    print("\n" + "="*60)
    print("  FAKE EMAIL DETECTION SYSTEM — Training & Evaluation")
    print("="*60)
    print(f"\n[i] Dataset: {len(df)} samples")
    print(f"[i] Spam ratio: {df['spam_label'].mean():.1%}")
    print(f"[i] Categories: {df['category_label'].value_counts().to_dict()}\n")

    X = df["text"].tolist()
    y_spam = df["spam_label"].tolist()
    y_cat  = df["category_label"].tolist()

    # ── Split ──────────────────────────────────────────────
    X_tr, X_te, ys_tr, ys_te, yc_tr, yc_te = train_test_split(
        X, y_spam, y_cat, test_size=0.2, random_state=42, stratify=y_spam
    )

    # ── Binary Spam Detector ───────────────────────────────
    print("─"*40)
    print("  [1] Binary Spam Detector (TF-IDF + GBM)")
    print("─"*40)
    spam_det = SpamDetector()
    spam_det.train(X_tr, ys_tr)
    spam_metrics = spam_det.evaluate(X_te, ys_te)

    print(f"  Accuracy : {spam_metrics['accuracy']:.4f}")
    print(f"  AUC-ROC  : {spam_metrics['auc_roc']:.4f}")
    print(f"\n{spam_metrics['report']}")

    # ── Multi-class Classifier ─────────────────────────────
    print("─"*40)
    print("  [2] Multi-Class Email Classifier (TF-IDF + LogReg)")
    print("─"*40)
    clf = EmailClassifier(model_type="logreg")
    cv_results = clf.cross_validate(X_tr, yc_tr, cv=5)
    clf.train(X_tr, yc_tr)
    cat_metrics = clf.evaluate(X_te, yc_te)

    print(f"  5-Fold CV Accuracy: {cv_results['cv_mean']:.4f} ± {cv_results['cv_std']:.4f}")
    print(f"  Test Accuracy     : {cat_metrics['accuracy']:.4f}")

    # ── Demo Single Email ──────────────────────────────────
    print("\n" + "─"*40)
    print("  [3] Live Demo — Analyze a sample email")
    print("─"*40)
    system = EmailDetectionSystem()
    system.spam_detector = spam_det
    system.classifier   = clf

    demo_email = {
        "subject": "URGENT: Submit your assignment by midnight!",
        "body": "Dear student, you must submit your final project before midnight tonight. Failure to comply will result in grade penalty.",
        "sender": "professor@university.edu"
    }
    result = system.analyze(demo_email)
    print(f"\n  Subject : {demo_email['subject']}")
    print(f"  Sender  : {demo_email['sender']}")
    print(f"  → Spam Detection : {result['spam_detection']['label']} "
          f"(p={result['spam_detection']['spam_probability']})")
    print(f"  → Category       : {result['category'].upper()}")
    print(f"  → Priority Score : {result['priority']['priority_score']} "
          f"[{result['priority']['priority_level']}]")

    # ── Visualisations ─────────────────────────────────────
    _plot_metrics(spam_metrics, cat_metrics, cv_results, df)

    print("\n[✓] All visualisations saved to outputs/")
    return spam_metrics, cat_metrics, cv_results


def _plot_metrics(spam_metrics, cat_metrics, cv_results, df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Email Detection System — Results Dashboard",
                 fontsize=16, fontweight="bold", y=1.02)

    # 1. Model Accuracy Comparison
    ax = axes[0, 0]
    models = ["Spam Detector\n(GBM)", "Multi-Class\n(LogReg)", "CV Mean\n(LogReg)"]
    scores = [
        spam_metrics["accuracy"],
        cat_metrics["accuracy"],
        cv_results["cv_mean"]
    ]
    bars = ax.bar(models, scores, color=["#E74C3C", "#3498DB", "#2ECC71"],
                  edgecolor="white", linewidth=1.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Model Accuracy Comparison", fontweight="bold")
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{score:.3f}", ha="center", fontweight="bold", fontsize=11)
    ax.axhline(0.9, color="gray", linestyle="--", alpha=0.5, label="90% threshold")
    ax.legend(fontsize=9)
    ax.set_facecolor("#F8F9FA")
    ax.grid(axis="y", alpha=0.3)

    # 2. Category Distribution
    ax = axes[0, 1]
    cat_counts = df["category_label"].value_counts()
    colors = ["#E74C3C", "#E67E22", "#3498DB", "#2ECC71", "#9B59B6"]
    wedges, texts, autotexts = ax.pie(
        cat_counts.values, labels=cat_counts.index,
        autopct="%1.1f%%", colors=colors[:len(cat_counts)],
        startangle=140, pctdistance=0.85
    )
    for at in autotexts:
        at.set_fontsize(9)
    ax.set_title("Email Category Distribution", fontweight="bold")

    # 3. Spam vs Ham
    ax = axes[1, 0]
    counts = df["spam_label"].value_counts()
    labels = ["Legitimate (Ham)", "Spam/Phishing"]
    vals   = [counts.get(0, 0), counts.get(1, 0)]
    ax.barh(labels, vals, color=["#2ECC71", "#E74C3C"],
            edgecolor="white", linewidth=1.5, height=0.5)
    ax.set_xlabel("Email Count", fontsize=11)
    ax.set_title("Ham vs Spam Distribution", fontweight="bold")
    for i, v in enumerate(vals):
        ax.text(v + 2, i, str(v), va="center", fontweight="bold")
    ax.set_facecolor("#F8F9FA")
    ax.grid(axis="x", alpha=0.3)

    # 4. CV Score Distribution
    ax = axes[1, 1]
    cv_scores = cv_results["cv_scores"]
    ax.bar(range(1, len(cv_scores)+1), cv_scores,
           color="#3498DB", edgecolor="white", linewidth=1.5, alpha=0.85)
    ax.axhline(cv_results["cv_mean"], color="#E74C3C", linestyle="--",
               linewidth=2, label=f"Mean={cv_results['cv_mean']:.3f}")
    ax.fill_between(
        [0.5, len(cv_scores)+0.5],
        cv_results["cv_mean"] - cv_results["cv_std"],
        cv_results["cv_mean"] + cv_results["cv_std"],
        color="#E74C3C", alpha=0.1, label=f"±{cv_results['cv_std']:.3f} std"
    )
    ax.set_xticks(range(1, len(cv_scores)+1))
    ax.set_xticklabels([f"Fold {i}" for i in range(1, len(cv_scores)+1)])
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_title("5-Fold Cross-Validation Scores", fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_facecolor("#F8F9FA")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/results_dashboard.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [✓] Dashboard saved → {OUTPUT_DIR}/results_dashboard.png")

    # Confusion matrix for multi-class
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    cm = np.array(cat_metrics["confusion_matrix"])
    im = ax2.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax2)
    labels = list(cat_metrics["classification_report"].keys())[:-3]
    ax2.set_xticks(range(len(labels)))
    ax2.set_yticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation=45, ha="right")
    ax2.set_yticklabels(labels)
    for i in range(len(cm)):
        for j in range(len(cm[0])):
            ax2.text(j, i, str(cm[i][j]), ha="center", va="center",
                     fontweight="bold",
                     color="white" if cm[i][j] > cm.max()/2 else "black")
    ax2.set_title("Confusion Matrix — Multi-Class Classifier", fontweight="bold")
    ax2.set_xlabel("Predicted Label")
    ax2.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [✓] Confusion matrix saved → {OUTPUT_DIR}/confusion_matrix.png")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    if DATASET_PATH and os.path.exists(DATASET_PATH):
        print(f"[i] Loading Enron dataset from: {DATASET_PATH}")
        df = load_enron_dataset(DATASET_PATH)
    else:
        print("[i] DATASET_PATH not set — using built-in synthetic dataset.")
        print("[i] To use Enron: set DATASET_PATH at the top of train_evaluate.py\n")
        df = build_demo_dataframe()

    run_pipeline(df)
