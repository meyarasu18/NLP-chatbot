import json
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

with open("../data/intents.json") as f:
    data = json.load(f)

texts = []
labels = []

for intent, phrases in data.items():
    for phrase in phrases:
        texts.append(phrase)
        labels.append(intent)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

pickle.dump(model, open("saved_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained")