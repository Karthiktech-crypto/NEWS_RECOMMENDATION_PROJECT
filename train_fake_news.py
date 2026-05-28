import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score

from preprocess import NLPPreprocessor
from utils import check_or_create_datasets, DATASETS_DIR, save_pickle_model

def train_fake_news_model():
    print("[INFO] Initializing Verification Training Dataset...")
    check_or_create_datasets()
    
    # 1. Load the generated CSV dataset
    df = pd.read_csv(os.path.join(DATASETS_DIR, "fake_or_real.csv"))
    nlp = NLPPreprocessor()
    
    print("[INFO] Appending text preprocessing transforms...")
    df['cleaned_text'] = df['text'].apply(nlp.clean_text)
    
    # 2. Extract vocabulary dimensions using a TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1,2))
    X = vectorizer.fit_transform(df['cleaned_text'])
    y = df['label']
    
    # 3. Fit a Passive-Aggressive Classification model
    classifier = PassiveAggressiveClassifier(max_iter=50, random_state=42, C=1.0)
    classifier.fit(X, y)
    
    print(f"[SUCCESS] Veracity validation fit complete. Self-Train Accuracy: {accuracy_score(y, classifier.predict(X))*100:.2f}%")
    
    # 4. Serialize model and vectorizer together as a payload dictionary
    payload = {
        "vectorizer": vectorizer,
        "classifier": classifier
    }
    save_pickle_model(payload, "fake_news_model.pkl")
    print("[INFO] Saved model to models/fake_news_model.pkl")

if __name__ == "__main__":
    train_fake_news_model()