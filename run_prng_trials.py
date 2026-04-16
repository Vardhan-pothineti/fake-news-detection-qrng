# run_prng_trials.py
import random
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json
import os

# CONFIG
IN_CSV = "news_clean.csv"
OUT_CSV = "prng_trials_results.csv"
N_TRIALS = 10   # start small; increase to 30-100 for a proper experiment
MAX_FEATURES = 5000
TEST_SIZE = 0.2
PRNG_BASE = 42

def run_single(seed, df):
    X = df['text'].values
    y = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=int(seed), stratify=y
    )
    tfidf = TfidfVectorizer(max_features=MAX_FEATURES)
    X_train_t = tfidf.fit_transform(X_train)
    X_test_t = tfidf.transform(X_test)
    model = LogisticRegression(max_iter=2000, random_state=int(seed))
    model.fit(X_train_t, y_train)
    y_pred = model.predict(X_test_t)
    return {
        "seed": int(seed),
        "acc": float(accuracy_score(y_test, y_pred)),
        "prec": float(precision_score(y_test, y_pred, zero_division=0)),
        "rec": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0))
    }

def main():
    if not os.path.exists(IN_CSV):
        raise SystemExit(f"Input file {IN_CSV} not found in {os.getcwd()}")
    df = pd.read_csv(IN_CSV)
    rnd = random.Random(PRNG_BASE)
    seeds = [rnd.randint(1, 2**31-1) for _ in range(N_TRIALS)]
    results = []
    for i, s in enumerate(seeds):
        print(f"Running trial {i+1}/{N_TRIALS} seed={s} ...")
        res = run_single(s, df)
        print(f"  acc={res['acc']:.4f} f1={res['f1']:.4f}")
        res["trial"] = i
        results.append(res)
    df_res = pd.DataFrame(results)
    df_res.to_csv(OUT_CSV, index=False)
    # summary
    summary = df_res.describe().loc[["mean","std","min","25%","50%","75%","max"]]
    print("\nSaved results to", OUT_CSV)
    print("\nSummary (by metric):\n", summary)
    # also write a JSON summary file
    with open("prng_summary.json","w") as f:
        json.dump({"N": N_TRIALS, "mean": df_res.mean().to_dict(), "std": df_res.std().to_dict()}, f, indent=2)
    print("Saved prng_summary.json")

if __name__ == "__main__":
    main()
