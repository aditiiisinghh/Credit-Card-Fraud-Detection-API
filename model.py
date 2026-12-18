"""Reproducible synthetic transaction classification experiment."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ['amount', 'hour', 'transactions_24h', 'distance_km']

def sample_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({'amount': rng.gamma(2, 60, n), 'hour': rng.integers(0, 24, n),
                         'transactions_24h': rng.poisson(3, n), 'distance_km': rng.exponential(20, n)})
    logits = -5 + 0.006 * data.amount + 0.35 * data.transactions_24h + 0.025 * data.distance_km
    labels = rng.binomial(1, 1 / (1 + np.exp(-logits)))
    return data, labels

def train():
    data, labels = sample_data()
    x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.25, stratify=labels, random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(x_train[FEATURES], y_train)
    probabilities = model.predict_proba(x_test[FEATURES])[:, 1]
    predicted = probabilities >= 0.5
    metrics = {'average_precision': float(average_precision_score(y_test, probabilities)),
               'precision': float(precision_score(y_test, predicted, zero_division=0)),
               'recall': float(recall_score(y_test, predicted, zero_division=0))}
    return model, metrics

if __name__ == '__main__':
    print(train()[1])
