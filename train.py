"""Train both classifiers, evaluate them, and save the fitted models."""
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from src.data import load_training_data, load_phishing_only_data
from src.models import train_models
from src.evaluation import evaluate

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    X, y = load_training_data(DATA / "URL dataset.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = train_models(X_train, y_train)

    phishing_X, phishing_y = load_phishing_only_data(DATA / "Phishing URLs.csv")
    results = {}
    predictions = {}
    for name, model in models.items():
        if name == "naive_bayes":
            test_pred = model.predict(X_test)
            phishing_pred = model.predict(phishing_X)
        else:
            test_pred = model.predict(X_test)
            phishing_pred = model.predict(phishing_X)
        predictions[name] = (test_pred, phishing_pred)
        results[name] = {
            "balanced_test": evaluate(y_test, test_pred),
            "phishing_only": evaluate(phishing_y, phishing_pred),
        }

    joblib.dump(models, MODEL_DIR / "phishing_models.joblib")
    (OUTPUT_DIR / "evaluation_results.json").write_text(json.dumps(results, indent=2))

    names = ["Naive Bayes", "Logistic Regression"]
    metrics = ["precision", "recall", "accuracy"]
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = range(len(metrics))
    for offset, model_name in [(-width/2, "naive_bayes"), (width/2, "logistic_regression")]:
        vals = [results[model_name]["balanced_test"][m] for m in metrics]
        ax.bar([i + offset for i in x], vals, width, label=model_name.replace("_", " ").title())
    ax.set_xticks(list(x), [m.title() for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on balanced held-out test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)

    print(json.dumps(results, indent=2))
    print(f"Saved model to: {MODEL_DIR / 'phishing_models.joblib'}")

if __name__ == "__main__":
    main()
