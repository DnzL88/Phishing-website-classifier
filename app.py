"""Flask API for the phishing URL classifier.

Run locally:
    pip install flask gunicorn pandas scikit-learn numpy
    python app.py                      # http://127.0.0.1:5000

Environment variables (all optional):
    TRAIN_CSV        path to the training CSV with 'url' and 'type' columns
                     (default: data/phishing_data.csv)
    MODEL_PATH       where trained models are cached (default: outputs/models.pkl)
    ALLOWED_ORIGINS  comma-separated origins allowed by CORS. Set this to your
                     GitHub Pages origin in production, e.g.
                     https://<username>.github.io  (default: *)
    PORT             port to listen on (default: 5000)
"""
import os
import pickle
from pathlib import Path

from flask import Flask, jsonify, request

from src.data import load_training_data
from src.models import train_models, predict_url

TRAIN_CSV = os.environ.get("TRAIN_CSV", "data/phishing_data.csv")
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "outputs/models.pkl"))
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")]
MAX_URL_LENGTH = 2048

app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    """Allow the GitHub Pages frontend to call this API (no flask-cors needed)."""
    origin = request.headers.get("Origin")
    if origin and ("*" in ALLOWED_ORIGINS or origin.lower() in [o.lower() for o in ALLOWED_ORIGINS]):
        response.headers["Access-Control-Allow-Origin"] = "*" if "*" in ALLOWED_ORIGINS else origin
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


def load_or_train_models():
    """Load cached models, or train them from TRAIN_CSV and cache the result."""
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    X, y = load_training_data(TRAIN_CSV)
    models = train_models(X, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(models, f)
    return models


MODELS = load_or_train_models()


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    url = str(payload.get("url", "")).strip()

    if not url:
        return jsonify({"error": "Enter a URL to check."}), 400
    if len(url) > MAX_URL_LENGTH:
        return jsonify({"error": f"URL is too long (max {MAX_URL_LENGTH} characters)."}), 400

    result = predict_url(url, MODELS)
    return jsonify({
        "url": url,
        "naive_bayes": str(result["naive_bayes"]),
        "logistic_regression": str(result["logistic_regression"]),
        "features": {k: int(v) for k, v in result["features"].items()},
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
