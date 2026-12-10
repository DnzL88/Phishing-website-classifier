"""Model implementations used in the project."""
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from .features import make_feature_frame

FEATURES = ["https", "url_length", "num_dots", "num_special_chars", "num_slashes"]

def _bin_feature(row):
    length = row["url_length"]
    dots = row["num_dots"]
    special = row["num_special_chars"]
    slashes = row["num_slashes"]
    return {
        "https": int(row["https"]),
        "url_length": "<20" if length < 20 else "20-50" if length <= 50 else "51-70" if length <= 70 else ">70",
        "num_dots": "<=1" if dots <= 1 else "2-4" if dots <= 4 else "5-7" if dots <= 7 else ">7",
        "num_special_chars": "<=2" if special <= 2 else "3-5" if special <= 5 else "6-9" if special <= 9 else ">=10",
        "num_slashes": "<=2" if slashes <= 2 else "3-4" if slashes <= 4 else "5-6" if slashes <= 6 else "7-9" if slashes <= 9 else ">9",
    }

class CategoricalNaiveBayes:
    """Laplace-smoothed Naive Bayes over the project's binned URL features."""
    CATEGORIES = {
        "https": [0, 1],
        "url_length": ["<20", "20-50", "51-70", ">70"],
        "num_dots": ["<=1", "2-4", "5-7", ">7"],
        "num_special_chars": ["<=2", "3-5", "6-9", ">=10"],
        "num_slashes": ["<=2", "3-4", "5-6", "7-9", ">9"],
    }

    def fit(self, X, y):
        self.classes_ = ["legitimate", "phishing"]
        self.priors_ = {}
        self.counts_ = {c: {f: defaultdict(int) for f in self.CATEGORIES} for c in self.classes_}
        self.class_counts_ = {c: int((y == c).sum()) for c in self.classes_}
        for c in self.classes_:
            self.priors_[c] = self.class_counts_[c] / len(y)
        for (_, row), label in zip(X.iterrows(), y):
            binned = _bin_feature(row)
            for feature, value in binned.items():
                self.counts_[label][feature][value] += 1
        return self

    def predict_one(self, row):
        binned = _bin_feature(row)
        scores = {}
        for c in self.classes_:
            score = np.log(self.priors_[c])
            for feature, value in binned.items():
                total = self.class_counts_[c]
                k = len(self.CATEGORIES[feature])
                count = self.counts_[c][feature][value]
                score += np.log((count + 1) / (total + k))
            scores[c] = score
        return max(scores, key=scores.get)

    def predict(self, X):
        return np.array([self.predict_one(row) for _, row in X.iterrows()])

def train_models(X, y):
    nb = CategoricalNaiveBayes().fit(X, y)
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X[FEATURES], y)
    return {"naive_bayes": nb, "logistic_regression": lr}

def predict_url(url, models):
    X = make_feature_frame([url])
    return {
        "naive_bayes": models["naive_bayes"].predict(X)[0],
        "logistic_regression": models["logistic_regression"].predict(X[FEATURES])[0],
        "features": X.iloc[0].to_dict(),
    }
