"""URL feature extraction shared by training and prediction."""
import re
import pandas as pd
from urllib.parse import urlparse

SPECIAL_CHARS = "!@#$%^&*_-;':"

def has_https(url: str) -> int:
    return int(str(url).lower().startswith("https"))

def count_special_chars(url: str) -> int:
    return sum(char in SPECIAL_CHARS for char in str(url))

def get_hostname(url):
    try:
        return urlparse(url if "://" in url else "//" + url).hostname or ""
    except ValueError:
        return ""

def count_subdomains(url):
    return max(0, len(get_hostname(url).split(".")) - 2)

def count_hyphens(url):
    return get_hostname(url).count("-")

def extract_url_features(url: str) -> dict:
    url = str(url).strip()
    return {
        "https": has_https(url),
        "url_length": len(url),
        "num_dots": url.count("."),
        "num_special_chars": count_special_chars(url),
        "num_slashes": url.count("/"),
        "num_subdomains": count_subdomains(url),
        "num_hyphens": count_hyphens(url),
    }

def make_feature_frame(urls) -> pd.DataFrame:
    return pd.DataFrame([extract_url_features(url) for url in urls])

