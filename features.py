# features.py  (updated: adds dataset-compatible URL features)
import re
import socket
import ssl
import time
from urllib.parse import urlparse

import requests
import tldextract
import whois

IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

SUSPICIOUS_KEYWORDS = [
    "login", "signin", "bank", "secure", "update", "confirm", "account",
    "verify", "webscr", "ebayisapi", "paypal", "wp-login", "auth"
]

# Words used by the dataset's "NumSensitiveWords" feature
SENSITIVE_WORDS = ["secure", "account", "webscr", "login",
                   "ebayisapi", "signin", "banking", "confirm"]

# Exact column order the model is trained on (must match train_tabular.py)
DATASET_FEATURE_COLUMNS = [
    'NumDots', 'SubdomainLevel', 'PathLevel', 'UrlLength', 'NumDash',
    'NumDashInHostname', 'AtSymbol', 'TildeSymbol', 'NumUnderscore',
    'NumPercent', 'NumQueryComponents', 'NumAmpersand', 'NumHash',
    'NumNumericChars', 'NoHttps', 'IpAddress', 'DomainInSubdomains',
    'DomainInPaths', 'HttpsInHostname', 'HostnameLength', 'PathLength',
    'QueryLength', 'DoubleSlashInPath', 'NumSensitiveWords',
]


def is_ip(hostname: str) -> int:
    return 1 if hostname and IP_RE.match(hostname) else 0


def count_digits(s: str) -> int:
    return sum(ch.isdigit() for ch in s)


def count_special(s: str) -> int:
    return sum(not ch.isalnum() for ch in s)


def safe_urlparse(raw_url: str):
    """Robust URL parser that never raises 'Invalid IPv6 URL'."""
    if not raw_url or not isinstance(raw_url, str):
        raw_url = ""
    url = raw_url.strip()
    url = re.sub(r'[\[\]]', '', url)

    if url.startswith(('http://', 'https://', 'ftp://')):
        try:
            return urlparse(url)
        except Exception:
            pass

    if not url.startswith(('http://', 'https://', 'ftp://')):
        url = 'http://' + url

    try:
        return urlparse(url)
    except Exception:
        return urlparse("http://invalid.url")


# ---------------------------------------------------------------------------
# NEW: features matching Phishing_Legitimate_full.csv (URL-only subset)
# ---------------------------------------------------------------------------
def extract_dataset_features(url: str) -> dict:
    """Return the 24 URL-only features used by the new model."""
    url = (url or "").strip()
    if not url.startswith(('http://', 'https://', 'ftp://')):
        url = "http://" + url          # the dataset URLs include a scheme

    p = safe_urlparse(url)
    host = (p.hostname or "").lower()
    path = p.path or ""
    query = p.query or ""
    low = url.lower()

    te = tldextract.extract(url)
    sub = te.subdomain.lower()
    dom = te.domain.lower()

    return {
        "NumDots": url.count("."),
        "SubdomainLevel": len(sub.split(".")) if sub else 0,
        "PathLevel": path.count("/"),
        "UrlLength": len(url),
        "NumDash": url.count("-"),
        "NumDashInHostname": host.count("-"),
        "AtSymbol": int("@" in url),
        "TildeSymbol": int("~" in url),
        "NumUnderscore": url.count("_"),
        "NumPercent": url.count("%"),
        "NumQueryComponents": len(query.split("&")) if query else 0,
        "NumAmpersand": url.count("&"),
        "NumHash": url.count("#"),
        "NumNumericChars": count_digits(url),
        "NoHttps": int(p.scheme != "https"),
        "IpAddress": is_ip(host),
        "DomainInSubdomains": int(bool(dom) and dom in sub),
        "DomainInPaths": int(bool(dom) and dom in path.lower()),
        "HttpsInHostname": int("https" in host),
        "HostnameLength": len(host),
        "PathLength": len(path),
        "QueryLength": len(query),
        "DoubleSlashInPath": int("//" in path),
        "NumSensitiveWords": sum(low.count(w) for w in SENSITIVE_WORDS),
    }


# ---------------------------------------------------------------------------
# OLD features (kept so the previous pipeline still works)
# ---------------------------------------------------------------------------
def extract_basic_features(url: str) -> dict:
    parsed = safe_urlparse(url)

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""
    scheme = parsed.scheme or "http"
    full = str(url)

    te = tldextract.extract(url)
    subdomain = te.subdomain
    suffix = te.suffix or "unknown"

    clean_hostname = hostname.split(':')[0] if hostname else ""
    has_ip = is_ip(clean_hostname)

    features = {}
    features["url_length"] = len(full)
    features["hostname_length"] = len(hostname)
    features["path_length"] = len(path)
    features["query_length"] = len(query)
    features["count_dots"] = hostname.count(".")
    features["count_dash"] = full.count("-")
    features["count_at"] = full.count("@")
    features["count_underscore"] = full.count("_")
    features["count_digits"] = count_digits(full)
    features["count_special"] = count_special(full)
    features["num_subdomains"] = len(subdomain.split(".")) if subdomain else 0
    features["has_ip"] = has_ip
    features["uses_https"] = 1 if scheme == "https" else 0
    features["has_port"] = 1 if ":" in hostname.split("/")[-1].split("?")[0] else 0
    features["suspicious_keyword_count"] = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in full.lower())
    features["tld"] = suffix
    features["digit_ratio"] = features["count_digits"] / (len(full) + 1)
    features["special_ratio"] = features["count_special"] / (len(full) + 1)
    return features


def safe_get_ssl_age(hostname: str, port: int = 443, timeout: float = 3.0):
    if not hostname or hostname == "invalid.url":
        return None
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((hostname, port), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
                not_before = ssl.cert_time_to_seconds(cert['notBefore'])
                age_days = (time.time() - not_before) / 86400
                not_after = ssl.cert_time_to_seconds(cert['notAfter'])
                valid_days_left = (not_after - time.time()) / 86400
                return {"age_days": age_days, "valid_days_left": valid_days_left}
    except Exception:
        return None


def safe_whois_age(domain: str):
    if not domain or domain == "unknown":
        return None
    try:
        w = whois.whois(domain)
        created = w.creation_date
        if isinstance(created, list):
            created = created[0] if created else None
        if not created:
            return None
        return (time.time() - created.timestamp()) / 86400
    except Exception:
        return None


def extract_network_features(url: str, timeout: float = 3.0) -> dict:
    parsed = safe_urlparse(url)
    hostname = parsed.hostname or ""
    result = {"ssl_age_days": None, "ssl_valid_days_left": None,
              "whois_age_days": None, "status_code": None, "num_redirects": None}

    ssl_info = safe_get_ssl_age(hostname, timeout=timeout)
    if ssl_info:
        result["ssl_age_days"] = ssl_info.get("age_days")
        result["ssl_valid_days_left"] = ssl_info.get("valid_days_left")

    te = tldextract.extract(url)
    domain = ".".join([part for part in [te.domain, te.suffix] if part])
    if domain:
        result["whois_age_days"] = safe_whois_age(domain)

    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; PhishDetector/1.0)"}
        resp = requests.get(url, timeout=timeout, allow_redirects=True, headers=headers, verify=False)
        result["status_code"] = resp.status_code
        result["num_redirects"] = len(resp.history)
    except Exception:
        pass
    return result