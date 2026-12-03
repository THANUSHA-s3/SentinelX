"""Synthetic training-data generator.

NOTE: This produces a *realistic-looking* labelled dataset so the project runs
offline out of the box. For production-grade accuracy, retrain on a real corpus
(PhishTank / OpenPhish / Kaggle 'Phishing Site URLs'):
    python -m sentinelx.train --csv your_urls.csv      (columns: url,label)
"""
import random
import string

LEGIT_DOMAINS = [
    "google.com", "youtube.com", "wikipedia.org", "amazon.in", "flipkart.com",
    "github.com", "stackoverflow.com", "microsoft.com", "apple.com", "linkedin.com",
    "irctc.co.in", "sbi.co.in", "hdfcbank.com", "icicibank.com", "axisbank.com",
    "paytm.com", "phonepe.com", "incometax.gov.in", "uidai.gov.in", "npci.org.in",
    "nptel.ac.in", "iitm.ac.in", "ndtv.com", "thehindu.com", "bbc.com", "nytimes.com",
    "netflix.com", "spotify.com", "zomato.com", "swiggy.com", "myntra.com",
    "python.org", "mozilla.org", "medium.com", "reddit.com", "quora.com",
    "paypal.com", "dropbox.com", "slack.com", "zoom.us", "udemy.com", "coursera.org",
    "jntua.ac.in", "svuniversity.edu.in", "nic.in", "india.gov.in", "isro.gov.in",
]
LEGIT_PATHS = [
    "", "/", "/home", "/about", "/products/item-{n}", "/news/{n}/article",
    "/search?q={w}&page={n}", "/login", "/account/settings", "/help/contact",
    "/docs/getting-started", "/blog/{w}-{w2}", "/en/{w}", "/user/{n}/profile",
    "/signin?continue=/dashboard", "/payments/history", "/courses/{w}",
]
WORDS = ["python", "travel", "recipe", "science", "movie", "cricket", "laptop",
         "career", "design", "weather", "college", "result", "timetable", "music"]

BRANDS = ["paypal", "google", "amazon", "microsoft", "apple", "netflix", "sbi",
          "hdfc", "icici", "paytm", "phonepe", "irctc", "flipkart", "facebook",
          "instagram", "whatsapp", "aadhaar", "incometax", "axis", "jio"]
BAD_TLDS = ["xyz", "top", "tk", "ml", "ga", "click", "link", "work", "icu", "buzz", "cf", "gq"]
BAD_WORDS = ["login", "verify", "secure", "update", "account", "kyc", "confirm",
             "wallet", "refund", "reward", "claim", "unlock", "otp", "suspend"]
SHORT = ["bit.ly", "tinyurl.com", "cutt.ly", "rb.gy", "t.co", "is.gd"]


def _rand(n, alphabet=string.ascii_lowercase + string.digits):
    return "".join(random.choice(alphabet) for _ in range(n))


def _typo(b):
    i = random.randrange(len(b))
    kind = random.choice(["swap", "sub", "dup", "num"])
    if kind == "swap" and len(b) > 2:
        return b[:i] + b[i - 1] + b[i + 1:] if i else b[1] + b[0] + b[2:]
    if kind == "dup":
        return b[:i] + b[i] + b[i:]
    if kind == "num":
        return b.replace("l", "1").replace("o", "0").replace("i", "1", 1) or b
    return b[:i] + random.choice(string.ascii_lowercase) + b[i + 1:]


def legit():
    d = random.choice(LEGIT_DOMAINS)
    if random.random() < 0.3:
        d = random.choice(["www.", "mail.", "accounts.", "m.", "docs.", "support."]) + d
    path = random.choice(LEGIT_PATHS).format(
        n=random.randint(1, 99999), w=random.choice(WORDS), w2=random.choice(WORDS))
    scheme = "https" if random.random() < 0.93 else "http"
    return f"{scheme}://{d}{path}"


def phishing():
    b = random.choice(BRANDS)
    w1, w2 = random.sample(BAD_WORDS, 2)
    tld = random.choice(BAD_TLDS)
    kind = random.choice(["sub", "typo", "hyphen", "ip", "short", "at", "punycode",
                          "long", "plain", "kyc"])
    scheme = "https" if random.random() < 0.55 else "http"
    if kind == "sub":
        u = f"{scheme}://{b}.{w1}-{_rand(5)}.{tld}/{w2}"
    elif kind == "typo":
        u = f"{scheme}://{_typo(b)}.{random.choice(['com', 'in', tld])}/{w1}"
    elif kind == "hyphen":
        u = f"{scheme}://{b}-{w1}-{w2}.{random.choice(['com', 'net', tld])}/index.php?id={_rand(8)}"
    elif kind == "ip":
        ip = ".".join(str(random.randint(1, 254)) for _ in range(4))
        u = f"http://{ip}/{b}/{w1}.php?session={_rand(12)}"
    elif kind == "short":
        u = f"http://{random.choice(SHORT)}/{_rand(6)}"
    elif kind == "at":
        u = f"{scheme}://{b}.com@{_rand(7)}.{tld}/{w1}"
    elif kind == "punycode":
        u = f"{scheme}://xn--{_rand(6)}-{b}.{tld}/{w1}"
    elif kind == "long":
        u = (f"{scheme}://{w1}.{b}.{w2}.{_rand(6)}.{tld}/{w1}/{w2}/"
             f"{_rand(10)}?token={_rand(24)}&redirect=%2F{w1}%2F{_rand(5)}")
    elif kind == "kyc":
        u = f"{scheme}://{b}bank-kyc-{_rand(4)}.{tld}/update?otp={random.randint(100000, 999999)}"
    else:
        u = f"{scheme}://{_rand(random.randint(8, 14))}.{tld}/{w1}/{w2}"
    return u


def make_dataset(n=6000, noise=0.03, seed=42):
    random.seed(seed)
    rows = []
    for _ in range(n // 2):
        rows.append((legit(), 0))
        rows.append((phishing(), 1))
    # label noise keeps metrics honest (real data is never perfectly clean)
    rows = [(u, (1 - y) if random.random() < noise else y) for u, y in rows]
    random.shuffle(rows)
    return rows
