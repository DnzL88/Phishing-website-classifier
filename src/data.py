"""Dataset loading and reproducible sampling."""
from pathlib import Path
import pandas as pd
from .features import make_feature_frame

SEED = 42

def load_training_data(path, sample_size=100000):
    dataset = pd.read_csv(path)

    if not {"url", "type"}.issubset(dataset.columns):
        raise ValueError("Training CSV must contain 'url' and 'type' columns.")

    # Remove missing and duplicate URLs
    dataset = dataset.dropna(subset=["url"])
    dataset = dataset.drop_duplicates(subset=["url"])

    # Calculate original class proportions
    proportions = dataset["type"].value_counts(normalize=True)  

    # Calculate proportional sample sizes
    phishing_count = round(sample_size * proportions["phishing"])
    legitimate_count = sample_size - phishing_count

    # Sample each class proportionately
    phishing_sample = dataset[
        dataset["type"] == "phishing"
    ].sample(n=phishing_count, random_state=42)

    legitimate_sample = dataset[
        dataset["type"] == "legitimate"
    ].sample(n=legitimate_count, random_state=42)

    # Combine and shuffle
    sampled = pd.concat(
        [phishing_sample, legitimate_sample]
    ).sample(frac=1, random_state=42).reset_index(drop=True)

    # Display sampling distribution
    print("\nSampled dataset distribution:")
    print(sampled["type"].value_counts())
    print(sampled["type"].value_counts(normalize=True) * 100)

    X = make_feature_frame(sampled["url"])
    y = sampled["type"].reset_index(drop=True)

    return X, y

def load_phishing_only_data(path, sample_size=20000):
    dataset = pd.read_csv(path)
    if not {"url", "type"}.issubset(dataset.columns):
        raise ValueError("Phishing CSV must contain 'url' and 'type' columns.")
    if len(dataset) < sample_size:
        sample_size = len(dataset)
    sample = dataset.sample(n=sample_size, random_state=SEED).reset_index(drop=True)
    X = make_feature_frame(sample["url"])
    y = sample["type"].reset_index(drop=True)
    return X, y
