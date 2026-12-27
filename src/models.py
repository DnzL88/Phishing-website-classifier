"""Model implementations used in the project."""
from bisect import bisect_left
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from .features import make_feature_frame

# Inclusive upper edge of each bin; anything above the last edge gets its own bin.
# Add one line here for each new feature (the name must match features.py).
BINS = {
    "https": [0],
    "url_length": [19, 50, 70],
    "num_dots": [1, 4, 7],
    "num_special_chars": [2, 5, 9],
    "num_slashes": [2, 4, 6, 9],
    "num_subdomains": [0, 1, 2],
    "num_hyphens": [0, 1, 3]
}
FEATURES = list(BINS)

def _bin_feature(row):
    return {f: bisect_left(edges, row[f]) for f, edges in BINS.items()}

class CategoricalNaiveBayes:
    """Laplace-smoothed Naive Bayes over the project's binned URL features."""

    def fit(self, X, y):
        self.classes_ = ["legitimate", "phishing"]
        self.priors_ = {}
        self.counts_ = {c: {f: defaultdict(int) for f in BINS} for c in self.classes_}
        self.class_counts_ = {c: int((y == c).sum()) for c in self.classes_}
        for c in self.classes_:
            self.priors_[c] = self.class_counts_[c] / len(y)
        for (_, row), label in zip(X.iterrows(), y):
            for feature, value in _bin_feature(row).items():
                self.counts_[label][feature][value] += 1
        return self

    def predict_one(self, row):
        binned = _bin_feature(row)
        scores = {}
        for c in self.classes_:
            score = np.log(self.priors_[c])
            for feature, value in binned.items():
                total = self.class_counts_[c]
                k = len(BINS[feature]) + 1
                count = self.counts_[c][feature][value]
                score += np.log((count + 1) / (total + k))
            scores[c] = score
        return max(scores, key=scores.get)

    def predict(self, X):
        return np.array([self.predict_one(row) for _, row in X.iterrows()])

    def train_models(self, X, y):
        nb = CategoricalNaiveBayes().fit(X, y)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(X[FEATURES], y)
        return {"naive_bayes": nb, "logistic_regression": lr}

    def predict_url(self, url, models):
        X = make_feature_frame([url])
        return {
            "naive_bayes": models["naive_bayes"].predict(X)[0],
            "logistic_regression": models["logistic_regression"].predict(X[FEATURES])[0],
            "features": X.iloc[0].to_dict(),
        }
