# train_model.py  <- XGBoost; works with BOTH dataset types:
#   1) URL dataset      (columns: url + label)          -> extract_basic_features()
#   2) Tabular dataset  (Phishing_Legitimate_full.csv,
#                        column CLASS_LABEL, no URLs)   -> 24 URL-only feature columns
import argparse
import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import DATASET_FEATURE_COLUMNS, extract_basic_features

LABEL_MAPPING = {
    'good': 0, 'legitimate': 0, 'safe': 0, 'benign': 0, '0': 0,
    'bad': 1, 'phishing': 1, 'malicious': 1, '1': 1,
}


def make_xgb():
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
        tree_method='hist',
        eval_metric='logloss',
    )


def report(clf, X_test, y_test):
    pred = clf.predict(X_test)
    print(f"\nXGBoost Accuracy: {clf.score(X_test, y_test):.4f}")
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=["legitimate", "phishing"]))


def save(clf, out_model):
    joblib.dump(clf, out_model)
    print(f"Model saved -> {out_model} ({os.path.getsize(out_model) / (1024 * 1024):.1f} MB)")


# ---------------------------------------------------------------------------
# Mode 2: tabular dataset (Phishing_Legitimate_full.csv)
# ---------------------------------------------------------------------------
def train_tabular(df, out_model):
    missing = [c for c in DATASET_FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing feature columns: {missing}")

    df = df.drop_duplicates(subset=DATASET_FEATURE_COLUMNS + ["CLASS_LABEL"])
    X = df[DATASET_FEATURE_COLUMNS]            # 'id' and HTML-based columns are NOT used
    y = df["CLASS_LABEL"].astype(int)          # 1 = phishing, 0 = legitimate
    print(f"Rows after dedupe: {len(df):,} | phishing={int(y.sum()):,} | legitimate={int((y == 0).sum()):,}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training XGBoost (tabular, 24 URL-only features)...")
    clf = make_xgb()
    clf.fit(X_train, y_train)
    report(clf, X_test, y_test)
    save(clf, out_model)
    print("\nNOTE: this model needs app.py that uses extract_dataset_features().")


# ---------------------------------------------------------------------------
# Mode 1: URL dataset (url + label columns)
# ---------------------------------------------------------------------------
def load_url_dataset(df):
    df.columns = [c.strip().lower() for c in df.columns]
    rename_map = {}
    for col in df.columns:
        if col in ['url', 'address', 'website', 'site']:
            rename_map[col] = 'url'
        elif col in ['label', 'type', 'class', 'target']:
            rename_map[col] = 'label'
    df = df.rename(columns=rename_map)

    if 'url' not in df.columns or 'label' not in df.columns:
        raise ValueError(f"Could not find URL or label column. Found: {list(df.columns)}")

    print("Original unique labels:", df['label'].unique())
    df['label'] = df['label'].astype(str).str.strip().str.lower().map(LABEL_MAPPING)
    if df['label'].isna().any():
        raise ValueError("Some labels could not be mapped to 0/1! Extend LABEL_MAPPING.")
    df['label'] = df['label'].astype(int)

    df = df.dropna(subset=['url'])
    df['url'] = df['url'].astype(str).str.strip()
    df = df.drop_duplicates(subset='url')
    print(f"Loaded {len(df):,} unique URLs")
    return df


def featurize_dataframe(df):
    print("Extracting features from URLs...")
    records = []
    for i, (url, label) in enumerate(zip(df["url"], df["label"]), 1):
        if i % 50000 == 0:
            print(f"Processed {i:,} URLs...")
        try:
            feats = extract_basic_features(url)
            feats["label"] = label
            records.append(feats)
        except Exception as e:
            print(f"Error with URL {url}: {e}")
    return pd.DataFrame(records)


def train_urls(df, out_model):
    df = load_url_dataset(df)
    feat_df = featurize_dataframe(df)

    X = feat_df.drop(columns=['label'])
    y = feat_df['label']

    numeric_features = [c for c in X.columns if c != 'tld']
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['tld']),
    ])
    clf = Pipeline(steps=[('pre', preprocessor), ('clf', make_xgb())])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training XGBoost (URL features)...")
    clf.fit(X_train, y_train)
    report(clf, X_test, y_test)
    save(clf, out_model)
    print("\nNOTE: this model needs app.py that uses extract_basic_features().")


# ---------------------------------------------------------------------------
def train(csv_path, out_model="model.pkl"):
    if not csv_path or not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    print(f"Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Columns: {len(df.columns)} -> {list(df.columns)[:8]}...")

    if "CLASS_LABEL" in df.columns:
        print("Detected: tabular dataset (CLASS_LABEL, no URL column)")
        train_tabular(df, out_model)
    else:
        print("Detected: URL dataset")
        train_urls(df, out_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Path to CSV")
    parser.add_argument("--out", type=str, default="model.pkl")
    args = parser.parse_args()
    train(csv_path=args.csv, out_model=args.out)
