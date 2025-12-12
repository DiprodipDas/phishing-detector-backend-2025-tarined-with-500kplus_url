# train_model.py  ← XGBoost + fixed label renaming + string-to-0/1 conversion
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier
from features import extract_basic_features
import os
import argparse

def load_dataset(csv_path=None):
    if csv_path and os.path.exists(csv_path):
        print(f"Loading dataset: {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"Original columns: {list(df.columns)}")

        # Normalize column names to lowercase
        df.columns = [col.strip().lower() for col in df.columns]

        # Auto-detect and rename URL and label columns
        rename_map = {}
        for col in df.columns:
            if col in ['url', 'address', 'website', 'site']:
                rename_map[col] = 'url'
            elif col in ['label', 'type', 'class', 'target']:
                rename_map[col] = 'label'

        if rename_map:
            df.rename(columns=rename_map, inplace=True)

        # Critical fix: Ensure 'url' and 'label' exist after renaming
        if 'url' not in df.columns or 'label' not in df.columns:
            raise ValueError(f"Could not find URL or label column. Found: {list(df.columns)}")

        # Convert string labels to numeric 0/1
        print("Original unique labels:", df['label'].unique())
        label_mapping = {'good': 0, 'legitimate': 0, 'safe': 0, '0': 0,
                         'bad': 1, 'phishing': 1, 'malicious': 1, '1': 1}
        df['label'] = df['label'].astype(str).str.lower().map(label_mapping)

        if df['label'].isna().any():
            raise ValueError("Some labels could not be mapped to 0/1! Check your CSV labels.")

        df['label'] = df['label'].astype(int)
        print(f"Labels converted → {df['label'].unique()} (0 = good, 1 = phishing)")

        print(f"Successfully loaded {len(df):,} URLs")
        return df

    else:
        print("No CSV provided → using demo dataset")
        return pd.DataFrame({
            "url": ["https://google.com", "http://fake-paypal.com"] * 50,
            "label": [0, 1] * 50
        })


def featurize_dataframe(df):
    print("Extracting features from URLs (5–15 minutes for 550k rows)...")
    records = []
    for i, url in enumerate(df["url"], 1):
        if i % 50000 == 0:
            print(f"Processed {i:,} URLs...")
        try:
            feats = extract_basic_features(url)
            feats["label"] = df.loc[df["url"] == url, "label"].iloc[0]
            records.append(feats)
        except Exception as e:
            print(f"Error with URL {url}: {e}")
    return pd.DataFrame(records)


def train(csv_path=None, out_model="model.pkl"):
    df = load_dataset(csv_path)
    feat_df = featurize_dataframe(df)

    X = feat_df.drop(columns=['label'])
    y = feat_df['label']

    numeric_features = [c for c in X.columns if c != 'tld']
    categorical_features = ['tld']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    print("Creating XGBoost model...")
    clf = Pipeline(steps=[
        ('pre', preprocessor),
        ('clf', XGBClassifier(
            n_estimators=600,
            max_depth=10,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
            tree_method='hist',
            eval_metric='logloss'
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training XGBoost (2–6 minutes)...")
    clf.fit(X_train, y_train)

    score = clf.score(X_test, y_test)
    print(f"\nXGBoost Accuracy: {score:.4f}")

    joblib.dump(clf, out_model)
    size_mb = os.path.getsize(out_model) / (1024 * 1024)
    print(f"Model saved → {out_model} ({size_mb:.1f} MB)")

    print("\nNow run: python app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, help="Path to CSV")
    parser.add_argument("--out", type=str, default="model.pkl")
    args = parser.parse_args()
    train(csv_path=args.csv, out_model=args.out)