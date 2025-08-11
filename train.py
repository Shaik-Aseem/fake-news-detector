import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

DATA_FILE = "data.csv"
MODEL_FILE = "model.joblib"

def load_data():
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=['text', 'label'])
    df['label'] = df['label'].astype(int)
    return df['text'].values, df['label'].values

def main():
    print("Loading data...")
    X, y = load_data()

    print(f"Total samples: {len(X)}")
    print("Label distribution:")
    print(pd.Series(y).value_counts())

    print("Building model pipeline...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2), lowercase=True)),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
    ])

    print("Training model on full dataset...")
    pipeline.fit(X, y)

    print(f"Saving model to {MODEL_FILE}...")
    joblib.dump(pipeline, MODEL_FILE)
    print("Training complete.")

if __name__ == "__main__":
    main()
