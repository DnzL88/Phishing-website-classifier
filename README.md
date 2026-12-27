# Phishing URL Classifier

**Project Link:** https://dnzl88.github.io/Phishing-website-classifier/

A website that classifies a URL as **phishing** or **legitimate** using only the text of the URL. It compares two models: a custom categorical Naive Bayes and scikit-learn's Logistic Regression.

- **Frontend:** `index.html`, hosted on GitHub Pages
- **Backend:** Flask (`app.py`), hosted on PythonAnywhere

## Features

Each URL is turned into seven features. The same code is used for training and prediction.

| Feature | Description | Naive Bayes bins |
|---|---|---|
| `https` | URL starts with `https` | 0, 1 |
| `url_length` | Number of characters | ≤19, 20–50, 51–70, >70 |
| `num_dots` | Number of `.` | 0–1, 2–4, 5–7, >7 |
| `num_special_chars` | Count of ``!@#$%^&*_-;':`` | 0–2, 3–5, 6–9, >9 |
| `num_slashes` | Number of `/` | 0–2, 3–4, 5–6, 7–9, >9 |
| `num_subdomains` | Hostname parts beyond two | 0, 1, 2, >2 |
| `num_hyphens` | Hyphens in the hostname | 0, 1, 2–3, >3 |

Logistic Regression uses the raw values rather than the bins.

## Data

**Source:** KAITHOLIKKAL, JISHNU K S; B, Arthi (2024), “Phishing URL dataset”, Mendeley Data, V1, doi: [10.17632/vfszbj9b36.1](https://doi.org/10.17632/vfszbj9b36.1)

This project uses **100,000 links** from the dataset to train and test the models. Rows with missing or duplicate URLs are removed first, then the links are sampled in the original class proportions (random seed 42).

The training CSV needs two columns: `url` and `type` (`phishing` or `legitimate`).

## Results

Test set of 20,000 URLs (14,223 legitimate, 5,777 phishing):

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Naive Bayes | 98.95% | 99.96% | 96.40% |
| Logistic Regression | 98.54% | 99.87% | 95.07% |

Confusion matrices:

| Model | True legitimate | False phishing | Missed phishing | True phishing |
|---|---|---|---|---|
| Naive Bayes | 14,221 | 2 | 208 | 5,569 |
| Logistic Regression | 14,216 | 7 | 285 | 5,492 |

## Project structure

```
├── index.html                  # Web interface
├── app.py                      # Flask backend
├── src/
│   ├── data.py                 # Loading and sampling
│   ├── features.py             # URL feature extraction
│   ├── models.py               # Naive Bayes and Logistic Regression
│   └── evaluation.py           # Metrics and confusion matrix
└── outputs/
    └── evaluation_results.json
```

## Adding a feature

1. Add the calculation to `extract_url_features` in `src/features.py`.
2. Add its bin edges under the same name in `BINS` in `src/models.py`.
3. Retrain and re-evaluate the models.

## Limitations

The classifier looks only at the URL, not at page content or domain reputation. The scores above come from one dataset and may be lower on real-world links, so a "legitimate" result does not guarantee that a link is safe.
