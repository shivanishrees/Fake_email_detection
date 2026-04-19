# 🛡️ Fake Email Detection System

A complete NLP + Machine Learning system for detecting spam/phishing emails,
classifying email categories, and prioritizing them. Built for cybersecurity
domain college presentations.

---

## 📁 Project Structure

```
email_system/
├── email_detector.py     # Core ML pipeline (SpamDetector, EmailClassifier, PriorityEngine)
├── train_evaluate.py     # Dataset loader, training, evaluation, visualisations
├── app.py                # Streamlit UI (bonus feature)
└── README.md             # This file
```

---

## 🔧 Installation

```bash
pip install scikit-learn pandas numpy matplotlib joblib streamlit
```

For BERT-based extension:
```bash
pip install transformers torch sentence-transformers
```

---

## 📦 Dataset Options

### 1. Enron Spam Dataset (Recommended)
- **Source**: https://www.kaggle.com/datasets/wcukierski/enron-email-dataset
- **Size**: ~500,000 emails, industry benchmark
- **Download**: The Kaggle CSV or the original CMU release
- **Setup**: In `train_evaluate.py`, set:
  ```python
  DATASET_PATH = "/path/to/enron_spam.csv"
  ```
- **Expected columns**: `Message` (text), `Spam` (0/1)

### 2. SpamAssassin Public Corpus
- https://spamassassin.apache.org/old/publiccorpus/
- Separate ham/spam folders — load with custom parser

### 3. SMS Spam Collection (simpler)
- https://archive.ics.uci.edu/dataset/228
- CSV with `label` (ham/spam) and `text`

### 4. Hugging Face (auto-download)
```python
from datasets import load_dataset
ds = load_dataset("TrainingDataPro/email-spam-classification")
```

---

## 🚀 Running the Code

### Train & Evaluate (CLI)
```bash
cd email_system
python train_evaluate.py
```

### Launch Streamlit UI
```bash
streamlit run app.py
```

---

## 📊 Model Architecture

### Binary Spam Detector
```
Raw Email Text
     ↓
Text Preprocessing (lowercase, URL/email/number tokens)
     ↓
TF-IDF Vectorizer (trigrams, 30,000 features, sublinear TF)
     ↓
Gradient Boosting Classifier (150 trees, depth=5)
     ↓
Ham / Spam-Phishing label + probability
```

### Multi-Class Email Classifier
```
Raw Email Text
     ↓
Text Preprocessing
     ↓
TF-IDF Vectorizer (bigrams, 20,000 features)
     ↓
Logistic Regression (multinomial, L2 regularization)
     ↓
Spam | Phishing | Promotions | Institutional | Personal
```

### Priority Engine
```
Email + Category
     ↓
Sender domain trust score
Urgency keyword count (urgent, deadline, submit…)
Phishing signal count
Caps ratio, exclamation marks, URL presence
     ↓
Weighted score formula (0–100)
     ↓
HIGH (≥75) | MEDIUM (45–74) | LOW (<45)
```

---

## 📈 Expected Accuracy (Enron Dataset)

| Model                          | Accuracy | AUC-ROC |
|--------------------------------|----------|---------|
| TF-IDF + Gradient Boosting     | 97–99%   | 0.99    |
| TF-IDF + Logistic Regression   | 92–95%   | 0.97    |
| TF-IDF + Naive Bayes           | 89–93%   | 0.95    |
| TF-IDF + Random Forest         | 95–97%   | 0.98    |

---

## 🔬 BERT Extension (Optional)

Replace TF-IDF with sentence embeddings for higher accuracy:

```python
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts)

clf = LogisticRegression(max_iter=500)
clf.fit(embeddings[train_idx], labels[train_idx])
```

Expected accuracy with BERT: **98–99.5%** on Enron.

---

## 🏫 College Presentation Notes

- **Domain**: Cybersecurity / NLP
- **Algorithms**: TF-IDF, Gradient Boosting, Logistic Regression
- **Metrics to highlight**: Accuracy, AUC-ROC, Precision, Recall, F1
- **Key differentiator**: Priority scoring engine (novel contribution)
- **Dataset**: Enron (cite: Klimt & Yang, 2004, ECML/PKDD)

---

## 📚 References

1. Klimt, B., & Yang, Y. (2004). The Enron Corpus: A New Dataset for Email Classification Research. ECML.
2. Sahami, M., et al. (1998). A Bayesian Approach to Filtering Junk E-Mail. AAAI Workshop.
3. Devlin, J., et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers. NAACL.
4. scikit-learn documentation: https://scikit-learn.org
