"""Dataset loading and reproducible sampling."""
from pathlib import Path
import pandas as pd
from .features import make_feature_frame

SEED = 42
N_PER_CLASS = 5000

def load_training_data(path, n_per_class=N_PER_CLASS):
    dataset = pd.read_csv(path)
    if not {"url", "type"}.issubset(dataset.columns):
        raise ValueError("Training CSV must contain 'url' and 'type' columns.")
    counts = dataset["type"].value_counts()
    if any(counts.get(label, 0) < n_per_class for label in ["legitimate", "phishing"]):
        raise ValueError(f"Need at least {n_per_class} examples of each class; found {counts.to_dict()}.")
    balanced = (dataset.groupby("type", group_keys=False)
                .sample(n=n_per_class, random_state=SEED)
                .sample(frac=1, random_state=SEED)
                .reset_index(drop=True))
    X = make_feature_frame(balanced["url"])
    y = balanced["type"].reset_index(drop=True)
    return X, y

def load_phishing_only_data(path, sample_size=5000):
    dataset = pd.read_csv(path)
    if not {"url", "type"}.issubset(dataset.columns):
        raise ValueError("Phishing CSV must contain 'url' and 'type' columns.")
    if len(dataset) < sample_size:
        sample_size = len(dataset)
    sample = dataset.sample(n=sample_size, random_state=SEED).reset_index(drop=True)
    X = make_feature_frame(sample["url"])
    y = sample["type"].reset_index(drop=True)
    return X, y
