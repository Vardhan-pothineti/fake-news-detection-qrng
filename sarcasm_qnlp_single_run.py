import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from qnlp_encoder import qnlp_encode

# Load data
df = pd.read_csv("Sarcasm_Headlines_CLEAN.csv")

# Load QRNG seed
with open("qrng_seeds.txt") as f:
    seed = int(f.readline().strip())

# Split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"],
    test_size=0.2,
    random_state=seed,
    stratify=df["label"]
)

# TF-IDF (QNLP base)
tfidf = TfidfVectorizer(max_features=3000, stop_words="english")
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# 🔹 QNLP Encoding
X_train_qnlp = qnlp_encode(X_train_vec, seed)
X_test_qnlp = qnlp_encode(X_test_vec, seed)

# AI Classifier
model = LogisticRegression(max_iter=2000, random_state=seed)
model.fit(X_train_qnlp, y_train)

# Predict
y_pred = model.predict(X_test_qnlp)

print("QNLP Sarcasm Accuracy:", accuracy_score(y_test, y_pred))
print("QNLP Sarcasm F1 Score:", f1_score(y_test, y_pred))
