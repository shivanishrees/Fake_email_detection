"""
============================================================
  Fake Email Detection System
  Module: email_detector.py
  Description: Core ML pipeline for spam/phishing detection,
               classification, and priority scoring.
  Dataset: Enron Email Dataset (or any CSV with label/text)
============================================================
"""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder
import joblib
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
#  1. TEXT PREPROCESSING
# ─────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """Clean and normalise email text."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)   # URLs
    text = re.sub(r"\S+@\S+", " emailtoken ", text)           # email addresses
    text = re.sub(r"\d+", " numtoken ", text)                  # numbers
    text = re.sub(r"[^a-z\s]", " ", text)                     # punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────
#  2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

URGENT_KEYWORDS = [
    "urgent", "immediately", "asap", "deadline", "submit", "due",
    "respond now", "action required", "time sensitive", "final notice",
    "limited time", "expires", "last chance"
]

PHISHING_SIGNALS = [
    "verify your account", "click here", "confirm your password",
    "bank account", "credit card", "ssn", "social security",
    "wire transfer", "western union", "lottery", "won", "prize",
    "nigerian", "inheritance", "free money", "claim now"
]

DOMAIN_TRUST = {
    "gmail.com": 0.8, "yahoo.com": 0.7, "outlook.com": 0.8,
    "hotmail.com": 0.65, "edu": 1.0, "gov": 1.0,
    "company.com": 0.85
}


def extract_features(email: dict) -> dict:
    """
    Extract hand-crafted features from an email dict.
    Keys: subject, body, sender, recipient
    """
    text = f"{email.get('subject', '')} {email.get('body', '')}"
    text_lower = text.lower()
    sender = email.get("sender", "")

    # Urgency score
    urgency = sum(kw in text_lower for kw in URGENT_KEYWORDS)

    # Phishing signal count
    phishing = sum(sig in text_lower for sig in PHISHING_SIGNALS)

    # Sender domain trust
    domain = sender.split("@")[-1] if "@" in sender else ""
    tld = domain.split(".")[-1] if "." in domain else ""
    trust = DOMAIN_TRUST.get(domain, DOMAIN_TRUST.get(tld, 0.5))

    # Basic text stats
    word_count = len(text.split())
    exclaim = text.count("!")
    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    has_url = int("http" in text_lower or "www." in text_lower)

    return {
        "urgency_score": urgency,
        "phishing_signals": phishing,
        "sender_trust": trust,
        "word_count": word_count,
        "exclamation_marks": exclaim,
        "caps_ratio": round(caps_ratio, 4),
        "has_url": has_url,
    }


# ─────────────────────────────────────────────
#  3. EMAIL CLASSIFIER (4 categories)
# ─────────────────────────────────────────────

class EmailClassifier:
    """
    Classifies emails into: Spam | Phishing | Promotions |
                             Education | Personal
    Uses TF-IDF + Logistic Regression pipeline.
    """

    CATEGORIES = ["spam", "phishing", "promotions", "education", "personal"]

    def __init__(self, model_type: str = "logreg"):
        self.model_type = model_type
        self.label_encoder = LabelEncoder()
        self.pipeline = self._build_pipeline()
        self.is_trained = False

    def _build_pipeline(self) -> Pipeline:
        tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20_000,
            sublinear_tf=True,
            min_df=2
        )
        if self.model_type == "logreg":
            clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
        elif self.model_type == "nb":
            clf = MultinomialNB(alpha=0.1)
        elif self.model_type == "rf":
            clf = RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                         random_state=42)
        else:
            clf = LogisticRegression(max_iter=1000)

        return Pipeline([("tfidf", tfidf), ("clf", clf)])

    def train(self, texts: list, labels: list):
        """Train the classifier."""
        processed = [preprocess_text(t) for t in texts]
        encoded = self.label_encoder.fit_transform(labels)
        self.pipeline.fit(processed, encoded)
        self.is_trained = True
        print(f"[✓] Classifier trained on {len(texts)} samples.")

    def predict(self, texts: list) -> list:
        """Return predicted category labels."""
        assert self.is_trained, "Model not trained yet."
        processed = [preprocess_text(t) for t in texts]
        encoded = self.pipeline.predict(processed)
        return self.label_encoder.inverse_transform(encoded).tolist()

    def predict_proba(self, texts: list) -> np.ndarray:
        """Return probability matrix (n_samples × n_classes)."""
        assert self.is_trained, "Model not trained yet."
        processed = [preprocess_text(t) for t in texts]
        return self.pipeline.predict_proba(processed)

    def evaluate(self, X_test: list, y_test: list) -> dict:
        """Full evaluation metrics."""
        y_pred = self.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred,
                              labels=self.label_encoder.classes_
                              if hasattr(self.label_encoder, "classes_") else None)
        return {
            "accuracy": round(acc, 4),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }

    def cross_validate(self, texts: list, labels: list, cv: int = 5) -> dict:
        """k-fold cross-validation."""
        processed = [preprocess_text(t) for t in texts]
        encoded = self.label_encoder.fit_transform(labels)
        scores = cross_val_score(self.pipeline, processed, encoded,
                                 cv=cv, scoring="accuracy", n_jobs=-1)
        return {
            "cv_mean": round(scores.mean(), 4),
            "cv_std": round(scores.std(), 4),
            "cv_scores": scores.tolist()
        }

    def save(self, path: str):
        joblib.dump({"pipeline": self.pipeline,
                     "label_encoder": self.label_encoder}, path)
        print(f"[✓] Model saved → {path}")

    def load(self, path: str):
        data = joblib.load(path)
        self.pipeline = data["pipeline"]
        self.label_encoder = data["label_encoder"]
        self.is_trained = True
        print(f"[✓] Model loaded ← {path}")


# ─────────────────────────────────────────────
#  4. SPAM / PHISHING DETECTOR (binary)
# ─────────────────────────────────────────────

class SpamDetector:
    """
    Binary classifier: legitimate (ham) vs fake (spam/phishing).
    Wraps TF-IDF + Gradient Boosting for robust detection.
    """

    def __init__(self):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 3),
                                      max_features=30_000,
                                      sublinear_tf=True)),
            ("clf", GradientBoostingClassifier(n_estimators=150,
                                               learning_rate=0.1,
                                               max_depth=5,
                                               random_state=42))
        ])
        self.is_trained = False

    def train(self, texts: list, labels: list):
        """labels: 0 = ham, 1 = spam/phishing"""
        processed = [preprocess_text(t) for t in texts]
        self.pipeline.fit(processed, labels)
        self.is_trained = True
        print(f"[✓] SpamDetector trained on {len(texts)} samples.")

    def detect(self, text: str) -> dict:
        """Returns label + probability for a single email."""
        assert self.is_trained, "Model not trained."
        processed = preprocess_text(text)
        proba = self.pipeline.predict_proba([processed])[0]
        label = "SPAM/PHISHING" if proba[1] >= 0.5 else "LEGITIMATE"
        return {
            "label": label,
            "spam_probability": round(float(proba[1]), 4),
            "ham_probability": round(float(proba[0]), 4),
        }

    def evaluate(self, X_test: list, y_test: list) -> dict:
        processed = [preprocess_text(t) for t in X_test]
        y_pred = self.pipeline.predict(processed)
        y_proba = self.pipeline.predict_proba(processed)[:, 1]
        return {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "auc_roc": round(roc_auc_score(y_test, y_proba), 4),
            "report": classification_report(y_test, y_pred,
                                            target_names=["Ham", "Spam"])
        }


# ─────────────────────────────────────────────
#  5. EMAIL PRIORITIZATION ENGINE
# ─────────────────────────────────────────────

class PriorityEngine:
    """
    Scores emails 0–100 based on:
      - Sender importance (domain trust)
      - Deadline / urgency keywords
      - Content length & richness
      - Category (education > personal > promotions > spam)
    """

    CATEGORY_BASE = {
        "education": 80,
        "personal": 60,
        "promotions": 30,
        "spam": 5,
        "phishing": 2
    }

    def score(self, email: dict, category: str) -> dict:
        features = extract_features(email)
        base = self.CATEGORY_BASE.get(category, 40)

        urgency_bonus = min(features["urgency_score"] * 8, 20)
        trust_bonus = features["sender_trust"] * 10
        caps_penalty = features["caps_ratio"] * 15
        phishing_penalty = features["phishing_signals"] * 12

        raw = base + urgency_bonus + trust_bonus - caps_penalty - phishing_penalty
        score = max(0, min(100, round(raw, 1)))

        if score >= 75:
            priority = "HIGH"
        elif score >= 45:
            priority = "MEDIUM"
        else:
            priority = "LOW"

        return {
            "priority_score": score,
            "priority_level": priority,
            "breakdown": {
                "base_score": base,
                "urgency_bonus": round(urgency_bonus, 1),
                "trust_bonus": round(trust_bonus, 1),
                "caps_penalty": round(caps_penalty, 1),
                "phishing_penalty": round(phishing_penalty, 1),
            }
        }


# ─────────────────────────────────────────────
#  6. FULL PIPELINE (convenience wrapper)
# ─────────────────────────────────────────────

class EmailDetectionSystem:
    """
    End-to-end system combining:
      SpamDetector + EmailClassifier + PriorityEngine
    """

    def __init__(self):
        self.spam_detector = SpamDetector()
        self.classifier = EmailClassifier(model_type="logreg")
        self.priority_engine = PriorityEngine()

    def analyze(self, email: dict) -> dict:
        """
        Analyze a single email.
        email = {"subject": ..., "body": ..., "sender": ...}
        Returns full analysis report.
        """
        sender = email.get("sender", "")
        subject = email.get("subject", "")
        body = email.get("body", "")
        
        # Combine sender, subject and body for classification
        text = f"SENDER: {sender} SUBJECT: {subject} BODY: {body}"

        spam_result = (
            self.spam_detector.detect(text)
            if self.spam_detector.is_trained
            else {"label": "UNKNOWN", "spam_probability": None}
        )
        category = (
            self.classifier.predict([text])[0]
            if self.classifier.is_trained
            else "unknown"
        )
        priority = self.priority_engine.score(email, category)
        features = extract_features(email)

        return {
            "spam_detection": spam_result,
            "category": category,
            "priority": priority,
            "features": features,
        }

    def train_all(self, df: pd.DataFrame):
        """
        Train both models from a DataFrame.
        Required columns: text, spam_label (0/1), category_label (str)
        """
        texts = df["text"].tolist()

        if "spam_label" in df.columns:
            self.spam_detector.train(texts, df["spam_label"].tolist())

        if "category_label" in df.columns:
            self.classifier.train(texts, df["category_label"].tolist())

        print("[✓] Full system trained.")
