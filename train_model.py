import argparse
import json
import os
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split

from extract_features import extract_features

SAMPLE_DATA = [
    {"url": "http://example.com", "label": 0},
    {"url": "https://secure.example.com/login", "label": 1},
    {"url": "http://bank-login.example.com/verify", "label": 1},
    {"url": "https://example.com/account", "label": 0},
    {"url": "http://192.168.0.1/login", "label": 1},
    {"url": "https://mybank.example.com/update", "label": 1},
    {"url": "https://github.com/username/repo", "label": 0},
    {"url": "http://verify.example.net/?id=123", "label": 1},
    {"url": "https://secure-login.example.org", "label": 1},
    {"url": "http://example.org/products?item=3", "label": 0},
    {"url": "https://account.example.com/settings", "label": 0},
    {"url": "http://www.example-bank.com/login", "label": 1},
    {"url": "https://support.example.com/secure", "label": 0},
    {"url": "http://update.example.com/credentials", "label": 1},
    {"url": "https://example.com/blog/post", "label": 0},
]


def load_dataset(dataset_path):
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
        if 'url' not in df.columns or 'label' not in df.columns:
            raise ValueError("Dataset must contain 'url' and 'label' columns.")
        return df[['url', 'label']].copy()

    return pd.DataFrame(SAMPLE_DATA)


def prepare_features(dataframe):
    X = [extract_features(url) for url in dataframe['url'].astype(str)]
    y = dataframe['label'].astype(int).values
    return X, y


def train_and_save_model(dataset_path='phishing_dataset.csv', model_path='model.pkl', metrics_path='metrics.json'):
    df = load_dataset(dataset_path)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(set(y)) > 1 else None
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1_score': f1_score(y_test, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'classification_report': classification_report(y_test, y_pred, zero_division=0, output_dict=True),
        'sample_dataset_rows': len(df),
    }

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    return model, metrics


def main():
    parser = argparse.ArgumentParser(description='Train phishing URL model and save artifacts.')
    parser.add_argument('--dataset', default='phishing_dataset.csv', help='Path to the dataset CSV file.')
    parser.add_argument('--model', default='model.pkl', help='Path to save trained model.')
    parser.add_argument('--metrics', default='metrics.json', help='Path to save performance metrics.')
    args = parser.parse_args()

    model, metrics = train_and_save_model(args.dataset, args.model, args.metrics)
    print('Training finished.')
    print(f"Model saved to {args.model}")
    print(f"Metrics saved to {args.metrics}")
    print('Performance:')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
