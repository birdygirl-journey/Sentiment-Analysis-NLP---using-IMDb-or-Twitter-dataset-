# sentiment_analysis.py

import pandas as pd
import numpy as np
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Download stopwords if not already available
nltk.download('stopwords')
from nltk.corpus import stopwords

# ----------------------------------------------
#  STEP 1: Create or Load Dataset
# ----------------------------------------------
# Example small dataset (can replace with IMDb or Twitter CSV)
data = {
    "text": [
        "I loved this movie! It was fantastic and emotional.",
        "Worst film ever. Waste of time and money.",
        "Absolutely wonderful acting and direction.",
        "Terrible script and bad acting.",
        "I really enjoyed this, amazing performance!",
        "Not my type of movie, quite boring.",
        "The visuals and music were beautiful.",
        "Plot made no sense. Very disappointing.",
        "A masterpiece. Brilliant work!",
        "Horrible experience, I walked out halfway."
    ],
    "label": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1 = positive, 0 = negative
}

df = pd.DataFrame(data)
print(" Sample Data:\n", df.head())

# ----------------------------------------------
#  STEP 2: Clean and Preprocess Text
# ----------------------------------------------
def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'http\S+', '', text)  # remove links
    text = re.sub(r'[^a-z\s]', '', text)  # keep only letters
    text = ' '.join([word for word in text.split() if word not in stopwords.words('english')])
    return text

df['clean_text'] = df['text'].apply(clean_text)

print("\n Cleaned Text:\n", df[['text', 'clean_text']].head())

# ----------------------------------------------
#  STEP 3: Convert Text to Features (TF-IDF)
# ----------------------------------------------
vectorizer = TfidfVectorizer(max_features=500)
X = vectorizer.fit_transform(df['clean_text']).toarray()
y = df['label']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ----------------------------------------------
#  STEP 4: Train Logistic Regression Model
# ----------------------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# ----------------------------------------------
#  STEP 5: Evaluate Model
# ----------------------------------------------
print("\n Accuracy:", accuracy_score(y_test, y_pred))
print("\n Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Plot confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Sentiment Analysis")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ----------------------------------------------
# STEP 6: Test with New Sentences
# ----------------------------------------------
sample_texts = [
    "I really hated this movie.",
    "Such a fantastic and enjoyable film!",
    "It was okay, not too bad but not great either."
]

sample_cleaned = [clean_text(t) for t in sample_texts]
sample_features = vectorizer.transform(sample_cleaned).toarray()
sample_pred = model.predict(sample_features)

for text, pred in zip(sample_texts, sample_pred):
    print(f"\n '{text}' → Sentiment:", "Positive " if pred == 1 else "Negative 😡")
