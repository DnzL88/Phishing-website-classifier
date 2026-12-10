"""Evaluation metrics and confusion-matrix helpers."""
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label="phishing", zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label="phishing", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=["legitimate", "phishing"]).tolist(),
    }
