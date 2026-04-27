import re
from urllib.parse import urlparse

FEATURE_NAMES = [
    "url_length",
    "dot_count",
    "hyphen_count",
    "digit_count",
    "starts_with_https",
    "fake_https_in_domain",
    "at_count",
    "question_count",
    "equal_count",
    "percent_count",
    "domain_length",
    "subdomain_count",
    "has_ip_address",
    "suspicious_keyword_count",
]


def extract_features(url):
    url = str(url).strip()
    parsed = urlparse(url)

    features = []
    features.append(len(url))
    features.append(url.count('.'))
    features.append(url.count('-'))
    features.append(sum(c.isdigit() for c in url))
    features.append(1 if url.lower().startswith("https") else 0)
    features.append(1 if "https" in parsed.netloc.lower() else 0)
    features.append(url.count('@'))
    features.append(url.count('?'))
    features.append(url.count('='))
    features.append(url.count('%'))
    features.append(len(parsed.netloc))
    features.append(parsed.netloc.count('.'))
    ip_pattern = r'\d+\.\d+\.\d+\.\d+'
    features.append(1 if re.search(ip_pattern, url) else 0)
    suspicious_keywords = ['login', 'verify', 'secure', 'account', 'update', 'bank']
    features.append(sum(word in url.lower() for word in suspicious_keywords))

    return features
