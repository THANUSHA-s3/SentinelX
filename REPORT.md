# SentinelX: An Explainable Machine-Learning Platform for Phishing and Scam-Message Detection

## Abstract
Phishing and SMS/WhatsApp scams (fake KYC, bank-block and prize messages) cause large financial losses,
especially in India's digital-payment ecosystem. Most detectors are black boxes; users and analysts cannot
see *why* a link was flagged. SentinelX is a full-stack system that classifies URLs and scam messages in
real time and explains each decision. Its core is a logistic-regression classifier implemented from scratch,
fed by 20 lexical and structural URL features, fused with social-engineering cue detection for messages,
and served through a REST API with a live dashboard.

## 1. Problem Statement
Design a lightweight, explainable system that (a) classifies a URL as safe / suspicious / phishing, and
(b) analyses a full message, combining link risk with scam-language cues, without relying on external
network look-ups.

## 2. Objectives
1. Build an end-to-end ML pipeline (features → training → evaluation → deployment).
2. Provide per-prediction explanations.
3. Detect brand typosquatting and region-specific scams (UPI, KYC, Aadhaar, IRCTC).
4. Keep the system dependency-free and retrainable on real datasets.

## 3. Literature Context (to expand in your final report)
Lexical URL classification, blacklists (PhishTank/OpenPhish), and heuristic approaches are widely studied.
Blacklists miss zero-day URLs; lexical models generalise to new URLs. Explainable AI (feature attribution,
as in linear-model coefficients, LIME/SHAP) improves analyst trust. *Add 8-10 citations from IEEE Xplore /
Google Scholar here.*

## 4. System Design
**Modules:** feature extractor, classifier, message analyser, fusion engine, REST server, SQLite store, dashboard.

**Features (20):** URL length, host length, dot count, host hyphens, digit ratio, '@' symbol, IP host,
subdomain depth, no-HTTPS, suspicious keywords, risky TLD, link shortener, punycode, host entropy,
path depth, query parameters, brand misuse, brand typosquat (Levenshtein), %-encoding, non-standard port.

**Classifier:** `p = σ(w·z + b)`, with `z = (x − μ)/σ`. Loss: binary cross-entropy + L2.
Optimiser: mini-batch gradient descent with learning-rate decay.

**Explainability:** contribution of feature *j* = `w_j · z_j`; the top-6 by magnitude are returned and plotted.
Positive contribution = pushes towards phishing.

**Multilingual cues:** scam phrases are matched in English (regex with word boundaries) and in Telugu and Hindi (substring match, since Indic scripts lack reliable word boundaries; zero-width joiners are stripped first).

**Message fusion:** `score = 0.75·max(URL risk) + 0.6·cue score (+0.1 if URL and cues co-occur)`;
with no URL, `score = 0.9·cue score`.

## 5. Implementation
Python 3 standard library only (`http.server`, `sqlite3`, `json`). Front end is a single HTML page with
vanilla JavaScript. 13 unit tests cover feature extraction, model learning, AUC, and end-to-end engine behaviour.

## 6. Results
| Split | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Train (4,800) | 95.98% | 96.53% | 95.36% | 95.94% | 0.974 |
| Test (1,200) | 95.83% | 96.23% | 95.25% | 95.74% | 0.969 |

Test confusion matrix: TP 562, FP 22, TN 588, FN 28. Train/test metrics are close, indicating no overfitting.

**Important limitation:** these figures are on *synthetic* data with 3% injected label noise (which caps
attainable accuracy near 97%). Replace with a real dataset and report those results for credibility.

## 7. Limitations
Lexical features only (no page content, WHOIS age or TLS certificate data); synthetic default data; scam-cue lists cover English, Telugu and Hindi script only (no romanised/transliterated text); a linear model cannot capture feature interactions.

## 8. Future Work
Real-corpus evaluation and model comparison (Naive Bayes, Random Forest, XGBoost); browser extension;
romanised Telugu/Hindi cues and more regional languages; WHOIS/domain-age and page-content features; WhatsApp/Telegram bot; federated retraining.

## 9. Conclusion
SentinelX shows that an interpretable, dependency-free model can deliver strong phishing detection while
telling users *why*, making it suitable for education, awareness tools, and as a base for a production system.

## Viva Q&A cheat-sheet
- **Why logistic regression?** Interpretable, fast, probabilistic output, and coefficients give explanations directly.
- **Why from scratch?** To demonstrate understanding of gradient descent, regularisation and evaluation.
- **How do you detect `paypa1.com`?** Levenshtein distance to known brand names.
- **What about false positives?** Three-level verdict (suspicious band) and explanations let users judge.
- **Is the data real?** The default is synthetic for offline use; the trainer accepts any real `url,label` CSV.
