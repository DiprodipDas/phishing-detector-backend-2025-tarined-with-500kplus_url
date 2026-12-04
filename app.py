# app.py  <- uses the dataset-compatible URL features
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

from features import DATASET_FEATURE_COLUMNS, extract_dataset_features

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.environ.get("MODEL_PATH", "model.pkl")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

print("Loading model...")
model = joblib.load(MODEL_PATH)
print("Model loaded successfully!")


@app.route("/")
def home():
    return "<h1>Phishing Detector API Running!</h1><p>Use your React frontend</p>"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        url = (data.get("url") or "").strip()
        if not url:
            return jsonify({"error": "No URL provided"}), 400

        feats = extract_dataset_features(url)
        X_df = pd.DataFrame([feats])[DATASET_FEATURE_COLUMNS]   # enforce column order

        prediction = int(model.predict(X_df)[0])
        proba = model.predict_proba(X_df)[0]

        return jsonify({
            "url": url,
            "result": "Phishing Website" if prediction == 1 else "Safe Website",
            "confidence": round(float(proba[prediction]), 4),
            "probability_phishing": round(float(proba[1]), 4),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=5000)
