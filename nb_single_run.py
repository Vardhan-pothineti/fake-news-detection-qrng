# nb_single_run.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("news_clean.csv")

X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'],
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

# TF-IDF tuned for NB
tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words='english'
)

X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

model = MultinomialNB(alpha=0.1)
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)

print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred))
print("Naive Bayes F1 Score:", f1_score(y_test, y_pred))
