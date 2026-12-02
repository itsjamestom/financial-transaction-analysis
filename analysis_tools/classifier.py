from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from analysis_tools.merchants import clean_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'models' / 'classifier.joblib'
DATA_PATH = ROOT / 'data' / 'training_data.csv'


def make_model():
    features = FeatureUnion([
        ('words', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ('characters', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)),
    ])
    return Pipeline([
        ('features', features),
        ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced', C=5, random_state=42)),
    ])


def train_model(data_path=DATA_PATH, model_path=MODEL_PATH):
    data = pd.read_csv(data_path).dropna(subset=['description', 'category']).copy()
    data['text'] = data['description'].map(clean_text)
    data = data[data['text'].ne('')].drop_duplicates(['text', 'category'])
    data['family'] = data['text'].str.replace(r'\bonline$','',regex=True).str.strip()
    families = data[['family', 'category']].drop_duplicates()
    _, held_out = train_test_split(families, test_size=0.25, random_state=42, stratify=families['category'])
    mask = data['family'].isin(held_out['family'])
    train, test = data.loc[~mask], data.loc[mask]
    model = make_model()
    model.fit(train['text'], train['category'])
    report = classification_report(test['category'], model.predict(test['text']), zero_division=0)
    model.fit(data['text'], data['category'])
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return report


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def categorize(frame, model, threshold=0.45):
    result = frame.copy()
    texts = result['description'].map(clean_text)
    probabilities = model.predict_proba(texts)
    indices = probabilities.argmax(axis=1)
    scores = probabilities.max(axis=1)
    labels = model.classes_[indices]
    result['category'] = [label if score >= threshold and text else 'Uncategorized' for label, score, text in zip(labels, scores, texts)]
    result['confidence'] = scores.round(3)
    credit = result['amount'] < 0
    result.loc[credit, 'category'] = 'Credit / refund'
    result.loc[credit, 'confidence'] = float('nan')
    return result
