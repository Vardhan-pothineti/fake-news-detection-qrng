import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from qnlp_encoder import qnlp_encode

# Load dataset
df = pd.read_csv("Sarcasm_Headlines_CLEAN.csv")
X = df["text"]
y = df["label"]

# Load QRNG seeds
with open("qrng_seeds.txt") as f:
    seeds = [int(line.strip()) for line in f.readlines()]

results = []

print("Running QNLP Sarcasm Trials...\n")

for i, seed in enumerate(seeds):
    print(f"Trial {i+1}/{len(seeds)} | Seed = {seed}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    tfidf = TfidfVectorizer(max_features=3000, stop_words="english")
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    # QNLP encoding
    X_train_q = qnlp_encode(X_train_vec, seed)
    X_test_q = qnlp_encode(X_test_vec, seed)

    model = LogisticRegression(max_iter=2000, random_state=seed)
    model.fit(X_train_q, y_train)

    y_pred = model.predict(X_test_q)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"  Accuracy = {acc:.4f}, F1 = {f1:.4f}\n")

    results.append([seed, acc, f1])

# Save results
results_df = pd.DataFrame(results, columns=["seed", "accuracy", "f1"])
results_df.to_csv("sarcasm_qnlp_trials_results.csv", index=False)

# Compute statistics
print("=== QNLP Sarcasm Statistics ===")
print(results_df[["accuracy", "f1"]].describe())
