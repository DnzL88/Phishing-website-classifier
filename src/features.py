"""URL feature extraction shared by training and prediction."""
import re
import pandas as pd
from urllib.parse import urlparse

SPECIAL_CHARS = "!@#$%^&*_-;':"

def has_https(url: str) -> int:
    return int(str(url).lower().startswith("https"))

def count_special_chars(url: str) -> int:
    return sum(char in SPECIAL_CHARS for char in str(url))

def extract_url_features(url: str) -> dict:
    url = str(url).strip()
    return {
        "https": has_https(url),
        "url_length": len(url),
        "num_dots": url.count("."),
        "num_special_chars": count_special_chars(url),
        "num_slashes": url.count("/"),
    }

def make_feature_frame(urls) -> pd.DataFrame:
    return pd.DataFrame([extract_url_features(url) for url in urls])

def count_subdomains(url):
    parsed_url = urlparse(
        url if "://" in url else "//" + url
    )

    domain = parsed_url.hostname or ""

    parts = domain.split(".")

    return max(0, len(parts) - 2)
    
def count_hyphens(url):
    parsed_url = urlparse(
        url if "://" in url else "//" + url
    )

    domain = parsed_url.hostname or ""

    return domain.count("-")
