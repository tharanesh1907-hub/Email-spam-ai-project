# Core Email Spam Detection Pipeline in Python (Tarun Dev M - Data Programmer)
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

nltk.download("stopwords", quiet=True)

# 1. Load dataset & safely encode labels (ham -> 0, spam -> 1)
df = pd.read_csv("email_spam_dataset.csv")
df["target"] = df["label"].astype(str).str.strip().str.lower().map({"ham": 0, "spam": 1})
df = df.dropna(subset=["text", "target"]).copy()
df["target"] = df["target"].astype(int)

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))


def clean_email(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)               # Strip HTML tags
    text = re.sub(r"http\S+|www\S+", " url ", text)  # Standardize URLs
    text = re.sub(r"[^a-z\s]", " ", text)            # Keep alphabetic tokens
    tokens = [stemmer.stem(w) for w in text.split() if w not in stop_words]
    return " ".join(tokens)


df["clean_text"] = df["text"].apply(clean_email)

# 2. Stratified 80-20 Train-Test Split & TF-IDF Vectorization
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["target"],
    test_size=0.20,
    random_state=42,
    stratify=df["target"],
)
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 3. Train & Evaluate Multinomial Naive Bayes and Logistic Regression
nb_model = MultinomialNB(alpha=1.0).fit(X_train_vec, y_train)
lr_model = LogisticRegression(max_iter=1000, C=1.0).fit(X_train_vec, y_train)

print("--- Naive Bayes Evaluation ---")
nb_preds = nb_model.predict(X_test_vec)
print(confusion_matrix(y_test, nb_preds))
print(classification_report(y_test, nb_preds, target_names=["Ham", "Spam"]))

print("--- Logistic Regression Evaluation ---")
lr_preds = lr_model.predict(X_test_vec)
print(confusion_matrix(y_test, lr_preds))
print(classification_report(y_test, lr_preds, target_names=["Ham", "Spam"]))


# 4. Human-in-the-loop Quarantine Prediction (50%-65% -> Review Recommended)
def predict_email(raw_message, model=lr_model):
    vec = vectorizer.transform([clean_email(raw_message)])
    spam_prob = model.predict_proba(vec)[0][1] * 100
    if spam_prob >= 65.0:
        return "SPAM", round(spam_prob, 2)
    elif spam_prob >= 50.0:
        return "REVIEW RECOMMENDED", round(spam_prob, 2)
    return "HAM", round(100.0 - spam_prob, 2)


if __name__ == "__main__":
    samples = [
        "URGENT! You have won a FREE cash prize. Click http://claim-now.xyz immediately!",
        "Hi team, please submit the Class 12 AI Project Logbook draft before Friday's lab session.",
        "ALERT: Your bank account will be suspended in 24 hours. Verify your password now!",
        "Reminder: Parent-Teacher Meeting is scheduled for Saturday at 10:00 AM in the auditorium.",
    ]
    print("--- Sample Predictions ---")
    for msg in samples:
        print(f"{msg[:50]}... -> {predict_email(msg)}")