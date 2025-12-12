# app.py  ← FIXED: No more JSON serializable errors
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os
import numpy as np  # ← add this

app = Flask(__name__)
CORS(app)  # allows your React frontend to connect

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
        url = data.get("url", "").strip()

        if not url:
            return jsonify({"error": "No URL provided"}), 400

        from features import extract_basic_features
        import pandas as pd

        # Extract features
        feats = extract_basic_features(url)
        X_df = pd.DataFrame([feats])

        # Predict
        prediction = int(model.predict(X_df)[0])
        proba = model.predict_proba(X_df)[0]
        
        # CRITICAL FIX: Convert numpy types → Python native types
        prob_phishing = float(proba[1])        # convert numpy.float32 → float
        confidence = float(proba[prediction])  # convert to Python float

        result = "Phishing Website" if prediction == 1 else "Safe Website"

        return jsonify({
            "url": url,
            "result": result,
            "confidence": round(confidence, 4),
            "probability_phishing": round(prob_phishing, 4)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)  # port 5000