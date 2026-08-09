"""
server.py — Flask API for Student Dropout Risk Predictor
"""
import os
import sys
import pickle
import logging
from pathlib import Path

from flask import Flask, request, jsonify

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.loader import load_data, prepare_data, get_stats
from src.models import DropoutClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

MODEL_PATH = Path(__file__).parent / "models" / "dropout_model.pkl"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_model():
    """Load pickled model or train+pickle if not found."""
    if MODEL_PATH.exists():
        logger.info(f"Loading model from {MODEL_PATH}")
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    else:
        logger.info("Model not found — training and saving")
        from src.pipeline import DropoutPipeline
        pipeline = DropoutPipeline()
        result = pipeline.run()
        # Save the classifier's model + scaler
        obj = {
            "model": pipeline.classifier.model,
            "scaler": pipeline.classifier.scaler,
            "feature_cols": [c for c in prepare_data(load_data()).columns
                             if c not in ["outcome", "label", "G3"]],
        }
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(obj, f)
        return obj


_model_cache = None


def get_model():
    global _model_cache
    if _model_cache is None:
        _model_cache = load_model()
    return _model_cache


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy"})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict dropout risk for a student.

    POST JSON body: dict of student features (column names must match dataset).
    Returns: {risk_class, probabilities: {dropout, at_risk, graduate}}
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400

    obj = get_model()
    model = obj["model"]
    scaler = obj["scaler"]
    feature_cols = obj["feature_cols"]

    try:
        import pandas as pd
        from sklearn.preprocessing import LabelEncoder

        df_row = pd.DataFrame([data])

        # Encode categorical columns
        binary_map = {
            "yes": 1, "no": 0,
            "GP": 1, "MS": 0,
            "M": 1, "F": 0,
            "U": 1, "R": 0,
            "LE3": 0, "GT3": 1,
            "T": 1, "A": 0,
        }
        for col in df_row.select_dtypes(include="object").columns:
            if col in ["Mjob", "Fjob", "reason", "guardian"]:
                le = LabelEncoder()
                # Fit on string values; handle unseen categories
                le.fit([str(v) for v in df_row[col].astype(str)] + ["unknown"])
                df_row[col] = le.transform(df_row[col].astype(str).map(lambda x: x if x else "unknown"))
            else:
                df_row[col] = df_row[col].map(binary_map).fillna(df_row[col])

        # Align columns to training order
        for col in feature_cols:
            if col not in df_row.columns:
                df_row[col] = 0
        X = df_row[feature_cols].values

        X_scaled = scaler.transform(X)

        pred = model.predict(X_scaled)[0]
        proba = model.predict_proba(X_scaled)[0]

        class_labels = list(model.classes_)
        label_map = {0: "dropout", 1: "at_risk", 2: "graduate"}
        probs = {}
        for i, cls in enumerate(class_labels):
            probs[label_map.get(cls, str(cls))] = round(float(proba[i]), 4)

        return jsonify({
            "risk_class": label_map.get(pred, str(pred)),
            "probabilities": probs,
        })

    except Exception as e:
        logger.exception("Prediction error")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5004))
    app.run(host="0.0.0.0", port=port, debug=False)
