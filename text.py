"""Scam-message analyser: extracts URLs from SMS / WhatsApp / email text and
scores social-engineering cues (urgency, OTP/KYC pressure, prize bait...)."""
import re

URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"')]+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|in|net|org|xyz|top|tk|ml|ga|click|link|co\.in|gov\.in)\b[^\s<>\"')]*",
    re.I,
)

CUES = [
    ("Urgency / threat", r"\b(urgent|immediately|within \d+ (hours?|minutes?)|last warning|expires? (today|soon)|act now|final notice)\b", 0.18),
    ("Account-block threat", r"\b(blocked|suspended|deactivated|will be (closed|disabled)|locked)\b", 0.18),
    ("KYC / verification pressure", r"\b(kyc|re-?verify|verify your|update your (pan|aadhaar|account|details))\b", 0.2),
    ("Credential / OTP request", r"\b(otp|cvv|pin|password|card number|upi pin)\b", 0.22),
    ("Prize / reward bait", r"\b(congratulations|you (have )?won|lottery|reward|cashback|free gift|claim (now|your))\b", 0.2),
    ("Refund / tax bait", r"\b(refund|income tax|tax return|electricity bill|pending bill)\b", 0.12),
    ("Job / money-for-work scam", r"\b(work from home|earn (rs|₹)|part[- ]time job|investment (plan|scheme)|double your money)\b", 0.15),
]

# Telugu + Hindi cues. Indic scripts have no reliable \b word boundaries, so these
# are matched as plain substrings. Labels mirror the English cues above.
CUES_INDIC = {
    "Urgency / threat": [
        "అత్యవసర", "తక్షణమే", "వెంటనే", "చివరి హెచ్చరిక",      # Telugu
        "तुरंत", "आज ही", "अंतिम चेतावनी", "जल्दी करें",          # Hindi
    ],
    "Account-block threat": [
        "బ్లాక్", "నిలిపివేయ", "మూసివేయ", "సస్పెండ్",
        "ब्लॉक", "बंद हो जाएगा", "बंद कर दिया", "निलंबित", "सस्पेंड",
    ],
    "KYC / verification pressure": [
        "కేవైసీ", "కెవైసి", "ఆధార్ అప్డేట్", "అప్డేట్ చేయండి", "ధృవీకరించ",
        "केवाईसी", "अपडेट करें", "सत्यापित",
    ],
    "Credential / OTP request": [
        "ఓటీపీ", "పిన్ నంబర్", "పాస్వర్డ్", "సీవీవీ", "కార్డ్ నంబర్",
        "ओटीपी", "पिन नंबर", "पासवर्ड", "सीवीवी", "कार्ड नंबर",
    ],
    "Prize / reward bait": [
        "అభినందనలు", "గెలుచుకున్నారు", "లాటరీ", "బహుమతి", "క్యాష్బ్యాక్",
        "बधाई", "जीत लिया", "आपने जीता", "लॉटरी", "इनाम", "कैशबैक",
    ],
    "Refund / tax bait": [
        "రీఫండ్", "ఆదాయపు పన్ను", "విద్యుత్ బిల్లు", "కరెంట్ బిల్లు",
        "रिफंड", "आयकर", "बिजली बिल",
    ],
    "Job / money-for-work scam": [
        "ఇంటి నుండి పని", "వర్క్ ఫ్రమ్ హోమ్", "పెట్టుబడి", "రెట్టింపు",
        "घर से काम", "निवेश", "दोगुना",
    ],
}
_WEIGHTS = {label: w for label, _, w in CUES}
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200c\u200d"))   # ZWNJ / ZWJ used in Telugu typing


def extract_urls(text: str):
    seen, out = set(), []
    for m in URL_RE.finditer(text):
        u = m.group(0).rstrip(".,;:!?")
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def analyse_cues(text: str):
    """Return (cue labels found, combined cue score 0..1) for English, Telugu and Hindi."""
    clean = text.translate(_ZERO_WIDTH)
    found, score = [], 0.0
    for label, pattern, weight in CUES:
        hit = re.search(pattern, clean, re.I) is not None
        if not hit:
            hit = any(term in clean for term in CUES_INDIC.get(label, ()))
        if hit:
            found.append(label)
            score += weight
    return found, min(score, 1.0)
