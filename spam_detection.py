# -*- coding: utf-8 -*-
"""updated spam detection.ipynb"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

"""LOAD DATA"""

file_path = 'spam.csv'
data = pd.read_csv(file_path, encoding='latin1')

# Keep only relevant columns and rename them
data = data[['v1', 'v2']]
data.columns = ['Category', 'Message']

data.info()

"""PREPROCESSING"""

label_encoder = LabelEncoder()
data['Category'] = label_encoder.fit_transform(data['Category'])

""" Visualize Class Distribution"""

plt.figure(figsize=(6,4))
sns.countplot(x='Category', data=data)
plt.title('Class Distribution (0 = Ham, 1 = Spam)')
plt.xlabel('Category')
plt.ylabel('Count')
plt.show()

"""SPLITTING DATA"""

X_train, X_test, y_train, y_test = train_test_split(
    data['Message'], data['Category'], test_size=0.2, random_state=42)

"""Text Vectorization using TF-IDF"""

tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

""" Model Training"""

nb_classifier = MultinomialNB()
nb_classifier.fit(X_train_tfidf, y_train)

"""Model Evaluation"""

y_pred = nb_classifier.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

"""Confusion Matrix"""

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

"""Prediction with Sample Messages"""

def predict_spam(message):
    message_tfidf = tfidf_vectorizer.transform([message])
    prediction = nb_classifier.predict(message_tfidf)[0]
    return 'Spam' if prediction == 1 else 'Ham'

""" Sample Predictions"""

sample_messages = [
    'Claim your free vacation now! Text WIN to 12345!',
]
for msg in sample_messages:
    print(f'Message: "{msg}" => Prediction: {predict_spam(msg)}')
