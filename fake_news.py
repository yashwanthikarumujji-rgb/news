# fake_news.py

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 📌 Download stopwords once
nltk.download('stopwords')
stop_words = set(stopwords.words("english"))

# 🧹 Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# 📰 Load dataset
print("Loading dataset...")
df = pd.read_csv(r"news\news.csv")  # path to your combined CSV

print("Cleaning text...")
df["text"] = df["text"].apply(clean_text)

# 👀 Dataset overview
print("Dataset shape:", df.shape)
print(df["label"].value_counts())

# 📊 Prepare features and labels
X = df["text"]
y = df["label"]

# 🔤 Convert text → TF-IDF vectors
vectorizer = TfidfVectorizer(max_features=5000)
X_vec = vectorizer.fit_transform(X)

# 🧪 Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# 🏋️ Train Logistic Regression
print("Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 📈 Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 🧪 Predict custom news
def predict_news(news_text):
    news_text = clean_text(news_text)
    vec = vectorizer.transform([news_text])
    pred = model.predict(vec)[0]
    return "REAL" if pred == 1 else "FAKE"

# ✅ Test examples
print(predict_news("NASA announces new Mars mission"))
print(predict_news("Aliens have invaded the White House"))

