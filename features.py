"""Lexical / structural URL feature extraction (no network access needed).

Every feature has a human-readable description so the model can EXPLAIN
its verdicts (Explainable AI is a core goal of SentinelX).
"""
import math
import re
from urllib.parse import urlparse, parse_qs

BRANDS = [
    "paypal", "google", "amazon", "microsoft", "apple", "facebook", "netflix",
    "instagram", "whatsapp", "linkedin", "dropbox", "github", "twitter",
    "sbi", "hdfc", "icici", "axis", "paytm", "phonepe", "irctc", "flipkart",
    "gpay", "airtel", "jio", "aadhaar", "uidai", "incometax", "npci", "razorpay",
]
SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "update", "secure", "account", "banking",
    "confirm", "password", "wallet", "suspend", "unlock", "kyc", "otp",
    "bonus", "free", "gift", "reward", "claim", "refund", "invoice", "alert",
]
RISKY_TLDS = {
    "xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "link", "work",
    "zip", "mov", "icu", "buzz", "rest", "country", "support", "loan", "cam",
}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "cutt.ly",
    "rb.gy", "shorturl.at", "tiny.cc", "rebrand.ly",
}
SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu", "nic"}

FEATURES = {
    "url_length": "Unusually long URL",
    "host_length": "Very long hostname",
    "num_dots": "Many dots / deep subdomain nesting",
    "host_hyphens": "Hyphens inside the domain name",
    "digit_ratio": "High share of digits in the URL",
    "has_at": "Contains '@' (hides the real destination)",
    "is_ip_host": "Uses a raw IP address instead of a domain",
    "subdomain_depth": "Many subdomain levels",
    "no_https": "Connection is not encrypted (no HTTPS)",
    "susp_words": "Contains phishing-style keywords (login, verify, kyc...)",
    "risky_tld": "Uses a TLD that is common in abuse (.xyz, .top, .tk...)",
    "is_shortener": "Link-shortener hides the destination",
    "has_punycode": "Punycode / look-alike unicode domain",
    "host_entropy": "Random-looking domain name (high entropy)",
    "path_depth": "Deeply nested path",
    "query_params": "Many query parameters",
    "brand_misuse": "Brand name used OUTSIDE the real registered domain",
    "brand_typo": "Domain is a typo-squat of a known brand",
    "encoded_chars": "Many %-encoded characters (obfuscation)",
    "odd_port": "Non-standard port number",
}

# Wording used when a feature is ABSENT / below average (so green bars read naturally).
FEATURES_LOW = {
    "url_length": "Normal-length URL",
    "host_length": "Short, normal hostname",
    "num_dots": "Simple domain structure (few dots)",
    "host_hyphens": "No hyphens in the domain name",
    "digit_ratio": "Few digits in the URL",
    "has_at": "No '@' trick",
    "is_ip_host": "Proper domain name (not a raw IP)",
    "subdomain_depth": "Few subdomain levels",
    "no_https": "Uses HTTPS encryption",
    "susp_words": "No phishing-style keywords",
    "risky_tld": "Normal domain ending (not .xyz/.top/.tk)",
    "is_shortener": "Not a link shortener",
    "has_punycode": "No look-alike unicode tricks",
    "host_entropy": "Readable, natural-looking domain name",
    "path_depth": "Shallow / simple path",
    "query_params": "Few query parameters",
    "brand_misuse": "No brand name misused",
    "brand_typo": "Not a typo-squat of a known brand",
    "encoded_chars": "No suspicious %-encoding",
    "odd_port": "Standard port",
}
FEATURE_NAMES = list(FEATURES)


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def entropy(s: str) -> float:
    if not s:
        return 0.0
    freq = {c: s.count(c) for c in set(s)}
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in freq.values())


def normalize(url: str) -> str:
    url = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    return url


def split_host(host: str):
    """Return (subdomains, registered_label, tld) using a light heuristic."""
    labels = host.split(".")
    if len(labels) < 2:
        return [], host, ""
    if len(labels) >= 3 and labels[-2] in SECOND_LEVEL and len(labels[-1]) == 2:
        return labels[:-3], labels[-3], ".".join(labels[-2:])
    return labels[:-2], labels[-2], labels[-1]


def extract(url: str) -> dict:
    full = normalize(url)
    p = urlparse(full)
    host = (p.hostname or "").lower()
    subs, label, tld = split_host(host)
    low = full.lower()
    is_ip = bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host))

    outside = " ".join(subs) + " " + p.path.lower() + " " + (p.query or "").lower()
    brand_misuse = int(any(b in outside for b in BRANDS) and label not in BRANDS)
    # brand typo-squat: label differs from a brand by 1-2 edits (and isn't the brand)
    typo = 0
    clean = label.replace("-", "")
    for b in BRANDS:
        if len(b) >= 5 and clean != b and levenshtein(clean, b) <= 1:
            typo = 1
        if len(b) >= 4 and clean != b and b in clean and len(clean) > len(b):
            typo = 1  # e.g. paypal-secure, hdfcbank-login
    digits = sum(ch.isdigit() for ch in full)
    return {
        "url_length": len(full),
        "host_length": len(host),
        "num_dots": host.count("."),
        "host_hyphens": host.count("-"),
        "digit_ratio": digits / max(len(full), 1),
        "has_at": int("@" in p.netloc or "@" in p.path),
        "is_ip_host": int(is_ip),
        "subdomain_depth": len(subs),
        "no_https": int(p.scheme != "https"),
        "susp_words": sum(w in low for w in SUSPICIOUS_WORDS),
        "risky_tld": int(tld.split(".")[-1] in RISKY_TLDS),
        "is_shortener": int(host in SHORTENERS),
        "has_punycode": int("xn--" in host),
        "host_entropy": entropy(label),
        "path_depth": len([s for s in p.path.split("/") if s]),
        "query_params": len(parse_qs(p.query)),
        "brand_misuse": brand_misuse,
        "brand_typo": typo,
        "encoded_chars": low.count("%"),
        "odd_port": int(p.port not in (None, 80, 443)),
    }


def vectorize(url: str):
    f = extract(url)
    return [float(f[n]) for n in FEATURE_NAMES]
