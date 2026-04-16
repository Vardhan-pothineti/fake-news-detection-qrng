import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# Load cleaned sarcasm dataset
df = pd.read_csv("sarcasm_clean.csv")

print("Loaded sarcasm data:", df.shape)
print("Label distribution:")
print(df["label"].value_counts())

# Use QRNG seed (take one from qrng_seeds.txt)
with open("qrng_seeds.txt", "r") as f:
    seed = int(f.readline().strip())

print("Using QRNG seed:", seed)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"],
    test_size=0.2,
    random_state=seed,
    stratify=df["label"]
)

# TF-IDF vectorization
tfidf = TfidfVectorizer(
    max_features=3000,
    stop_words="english"
)

X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# Logistic Regression model
model = LogisticRegression(max_iter=2000, random_state=seed)
model.fit(X_train_vec, y_train)

# Prediction
y_pred = model.predict(X_test_vec)

# Evaluation
print("Sarcasm Accuracy:", accuracy_score(y_test, y_pred))
print("Sarcasm F1 Score:", f1_score(y_test, y_pred))
