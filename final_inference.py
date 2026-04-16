# final_inference.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from qnlp_encoder import qnlp_encode

# ---------------------------
# Load QRNG seed
# ---------------------------
with open("qrng_seeds.txt") as f:
    seed = int(f.readline().strip())

print("Using QRNG seed:", seed)

# ---------------------------
# Train Fake News Model
# ---------------------------
fake_df = pd.read_csv("news_clean.csv")

fake_tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
X_fake = fake_tfidf.fit_transform(fake_df["text"])
y_fake = fake_df["label"]

fake_model = LogisticRegression(max_iter=2000, random_state=seed)
fake_model.fit(X_fake, y_fake)

print("Fake news model loaded.")

# ---------------------------
# Train Sarcasm Model (QNLP)
# ---------------------------
sar_df = pd.read_csv("Sarcasm_Headlines_CLEAN.csv")

sar_tfidf = TfidfVectorizer(max_features=3000, stop_words="english")
X_sar = sar_tfidf.fit_transform(sar_df["text"])
y_sar = sar_df["label"]

X_sar_qnlp = qnlp_encode(X_sar, seed)

sar_model = LogisticRegression(max_iter=2000, random_state=seed)
sar_model.fit(X_sar_qnlp, y_sar)

print("Sarcasm QNLP model loaded.")

# ---------------------------
# Classification Logic
# ---------------------------
def classify_text(text):
    text_lower = text.lower()
    word_count = len(text.split())

    sarcasm_cues = [
        "oh great", "yeah right", "sure", "as if",
        "another", "wow", "amazing"
    ]

    # If sarcasm cues exist → Sarcasm
    if any(cue in text_lower for cue in sarcasm_cues):
        X_input_sar = sar_tfidf.transform([text])
        X_input_qnlp = qnlp_encode(X_input_sar, seed)
        sar_pred = sar_model.predict(X_input_qnlp)[0]

        return "SARCASTIC" if sar_pred == 1 else "NON-SARCASTIC"

    # Otherwise → Fake News
    X_input_fake = fake_tfidf.transform([text])
    fake_pred = fake_model.predict(X_input_fake)[0]

    return "FAKE NEWS" if fake_pred == 1 else "REAL NEWS"


# ---------------------------
# TEST CASES (FOR DEMO)
# ---------------------------
print("\n--- FINAL CLASSIFICATION OUTPUT ---\n")

test_samples = [
    "Breaking news: Scientists confirm water can cure all diseases overnight",
    "Oh great, another meeting that could have been an email",
    "The government announced new education reforms today"
]

for text in test_samples:
    print("Text:", text)
    print("Prediction:", classify_text(text))
    print("-" * 60)
# ---------------------------
# INTERACTIVE USER INPUT MODE
# ---------------------------
print("\n=== INTERACTIVE MODE ===")
print("Type 'exit' to stop\n")

while True:
    user_text = input("Enter text to classify: ")

    if user_text.lower() == "exit":
        print("Exiting interactive mode.")
        break

    prediction = classify_text(user_text)
    print("Prediction:", prediction)
    print("-" * 60)

