import pickle
import numpy as np
from keras.datasets import imdb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ------------------------------
# 1. Load and decode IMDB data
# ------------------------------
num_words = 5000
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=num_words)

word_index = imdb.get_word_index()
reverse_word_index = {v: k for k, v in word_index.items()}

def decode_review(sequence):
    # Decode integer sequence back to words
    return " ".join([reverse_word_index.get(i - 3, "?") for i in sequence])

X_train_text = [decode_review(seq) for seq in X_train]
X_test_text  = [decode_review(seq) for seq in X_test]

# ------------------------------------
# 2. TF-IDF Vectorization
# ------------------------------------
vectorizer = TfidfVectorizer(stop_words='english', max_features=num_words)
X_train_tfidf = vectorizer.fit_transform(X_train_text)
X_test_tfidf  = vectorizer.transform(X_test_text)

print(f"TF-IDF matrix shape: {X_train_tfidf.shape}")

# ------------------------------------
# 3. Train a classifier
# ------------------------------------
model = LogisticRegression(max_iter=200, C=1.0)
model.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {acc:.4f}")

# ------------------------------------
# 4. Save model and vectorizer
# ------------------------------------
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("Model and vectorizer saved to disk.")