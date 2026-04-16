# run_qrng_trials.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os
import json

# CONFIG
IN_CSV = "news_clean.csv"
SEED_FILE = "qrng_seeds.txt"
OUT_CSV = "qrng_trials_results.csv"
MAX_FEATURES = 5000
TEST_SIZE = 0.2

def run_single(seed, df):
    X = df['text'].values
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=int(seed),
        stratify=y
    )

    tfidf = TfidfVectorizer(max_features=MAX_FEATURES)
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    model = LogisticRegression(max_iter=2000, random_state=int(seed))
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    return {
        "seed": int(seed),
        "acc": float(accuracy_score(y_test, y_pred)),
        "prec": float(precision_score(y_test, y_pred, zero_division=0)),
        "rec": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0))
    }

def main():
    if not os.path.exists(IN_CSV):
        raise SystemExit("news_clean.csv not found")

    if not os.path.exists(SEED_FILE):
        raise SystemExit("qrng_seeds.txt not found")

    df = pd.read_csv(IN_CSV)

    with open(SEED_FILE, "r") as f:
        seeds = [int(line.strip()) for line in f if line.strip()]

    print(f"Running {len(seeds)} QRNG trials...")

    results = []
    for i, s in enumerate(seeds):
        print(f"QRNG Trial {i+1}/{len(seeds)} | seed={s}")
        res = run_single(s, df)
        print(f"  acc={res['acc']:.4f} f1={res['f1']:.4f}")
        res["trial"] = i
        results.append(res)

    df_res = pd.DataFrame(results)
    df_res.to_csv(OUT_CSV, index=False)

    summary = {
        "mean": df_res.mean().to_dict(),
        "std": df_res.std().to_dict(),
        "min": df_res.min().to_dict(),
        "max": df_res.max().to_dict()
    }

    with open("qrng_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved QRNG results to:", OUT_CSV)
    print("Saved QRNG summary to: qrng_summary.json")

if __name__ == "__main__":
    main()
