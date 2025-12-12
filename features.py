# features.py
import re
import tldextract
from urllib.parse import urlparse
import socket
import ssl
import requests
import whois
import time

# Regex for pure IPv4 address
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

SUSPICIOUS_KEYWORDS = [
    "login", "signin", "bank", "secure", "update", "confirm", "account",
    "verify", "webscr", "ebayisapi", "paypal", "wp-login", "auth"
]

def is_ip(hostname: str) -> int:
    return 1 if hostname and IP_RE.match(hostname) else 0

def count_digits(s: str) -> int:
    return sum(ch.isdigit() for ch in s)

def count_special(s: str) -> int:
    return sum(not ch.isalnum() for ch in s)


def safe_urlparse(raw_url: str):
    """
    Extremely robust URL parser that NEVER raises 'Invalid IPv6 URL'
    Handles: [::1], raw IPs, missing scheme, garbage, unbalanced brackets, etc.
    """
    if not raw_url or not isinstance(raw_url, str):
        raw_url = ""
    url = raw_url.strip()

    # CRITICAL FIX: Remove square brackets — they trigger Python's aggressive IPv6 parser
    # This is the #1 cause of "Invalid IPv6 URL" crashes
    url = re.sub(r'[\[\]]', '', url)

    # If already has scheme, try parsing directly
    if url.startswith(('http://', 'https://', 'ftp://')):
        try:
            return urlparse(url)
        except:
            pass

    # Add scheme if missing
    if not url.startswith(('http://', 'https://', 'ftp://')):
        if url.startswith('www.'):
            url = 'http://' + url
        else:
            url = 'http://' + url

    # Final safe parse
    try:
        return urlparse(url)
    except:
        # Absolute last resort — return dummy parsed object
        return urlparse("http://invalid.url")


def extract_basic_features(url: str) -> dict:
    """
    Fast features that do NOT require network calls.
    Now 100% safe against malformed URLs.
    """
    parsed = safe_urlparse(url)

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""
    scheme = parsed.scheme or "http"
    full = str(url)

    # Safe TLD extraction (tldextract is very forgiving)
    te = tldextract.extract(url)  # Better: pass original URL, not just hostname
    subdomain = te.subdomain
    domain = te.domain
    suffix = te.suffix or "unknown"

    # Fix hostname for port (e.g., example.com:8080 → hostname becomes "example.com:8080")
    # urlparse keeps port in netloc, so we extract clean hostname without port
    clean_hostname = hostname.split(':')[0] if hostname else ""
    # Re-check IP on clean hostname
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
    features["has_port"] = 1 if ":" in hostname.split("/")[-1].split("?")[0] else 0  # robust port check
    features["suspicious_keyword_count"] = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in full.lower())
    features["tld"] = suffix
    features["digit_ratio"] = features["count_digits"] / (len(full) + 1)
    features["special_ratio"] = features["count_special"] / (len(full) + 1)

    return features


def safe_get_ssl_age(hostname: str, port: int = 443, timeout: float = 3.0):
    """Return certificate age in days or None on failure."""
    if not hostname or hostname == "invalid.url":
        return None
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((hostname, port), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=hostname) as ssock:
                cert = ssock.getpeercert()
                not_before = ssl.cert_time_to_seconds(cert['notBefore'])
                age_days = (time.time() - not_before) / (86400)
                not_after = ssl.cert_time_to_seconds(cert['notAfter'])
                valid_days_left = (not_after - time.time()) / 86400
                return {"age_days": age_days, "valid_days_left": valid_days_left}
    except Exception:
        return None


def safe_whois_age(domain: str):
    """Return domain age in days or None."""
    if not domain or domain == "unknown":
        return None
    try:
        w = whois.whois(domain)
        created = w.creation_date
        if isinstance(created, list):
            created = created[0] if created else None
        if not created:
            return None
        age_days = (time.time() - created.timestamp()) / 86400
        return age_days
    except Exception:
        return None


def extract_network_features(url: str, timeout: float = 3.0) -> dict:
    """Optional: slow network-based features."""
    parsed = safe_urlparse(url)
    hostname = parsed.hostname or ""

    result = {
        "ssl_age_days": None,
        "ssl_valid_days_left": None,
        "whois_age_days": None,
        "status_code": None,
        "num_redirects": None
    }

    # SSL info
    ssl_info = safe_get_ssl_age(hostname, timeout=timeout)
    if ssl_info:
        result["ssl_age_days"] = ssl_info.get("age_days")
        result["ssl_valid_days_left"] = ssl_info.get("valid_days_left")

    # WHOIS age
    te = tldextract.extract(url)
    domain = ".".join([part for part in [te.domain, te.suffix] if part])
    if domain:
        result["whois_age_days"] = safe_whois_age(domain)

    # HTTP request
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; PhishDetector/1.0)"}
        resp = requests.get(url, timeout=timeout, allow_redirects=True, headers=headers, verify=False)
        result["status_code"] = resp.status_code
        result["num_redirects"] = len(resp.history)
    except Exception:
        pass

    return result