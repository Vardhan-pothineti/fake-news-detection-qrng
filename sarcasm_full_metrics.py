import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from qnlp_encoder import qnlp_encode

# Load dataset
df = pd.read_csv("Sarcasm_Headlines_CLEAN.csv")
X = df["text"]
y = df["label"]

# Use fixed QRNG seed for reproducibility
seed = 1987144616

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=seed, stratify=y
)

# TF-IDF
tfidf = TfidfVectorizer(max_features=3000, stop_words="english")
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# QNLP encoding
X_train_q = qnlp_encode(X_train_vec, seed)
X_test_q = qnlp_encode(X_test_vec, seed)

# Train model
model = LogisticRegression(max_iter=2000, random_state=seed)
model.fit(X_train_q, y_train)

# Predictions
y_pred = model.predict(X_test_q)
y_prob = model.predict_proba(X_test_q)[:, 1]

# Metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

cm = confusion_matrix(y_test, y_pred)
TN, FP, FN, TP = cm.ravel()

specificity = TN / (TN + FP)
fpr = FP / (FP + TN)

# Print results
print("\n=== CONFUSION MATRIX ===")
print(cm)

print("\n=== CLASSIFICATION METRICS ===")
print(f"Accuracy     : {acc:.4f}")
print(f"Precision    : {prec:.4f}")
print(f"Recall       : {rec:.4f}")
print(f"F1-score     : {f1:.4f}")
print(f"Specificity  : {specificity:.4f}")
print(f"FPR          : {fpr:.4f}")
print(f"ROC-AUC      : {auc:.4f}")
