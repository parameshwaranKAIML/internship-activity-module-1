# SmartGuard AI — Unified Intelligent Spam & Phishing Detection System

**SmartGuard AI** is a lightweight, local-first, CPU-only machine learning and explainable AI web application that independently analyzes **Email messages**, **SMS messages**, and **URLs** for spam and phishing-related indicators—without cloud services, LLM APIs, or outbound network requests.

> **Important Disclaimer:** SmartGuard AI is an academic AIML portfolio and decision-support tool. It **does not guarantee** complete protection or that any message or URL is 100% safe. In particular, the URL structural model has **56.67% test phishing recall** (`52` false negatives on `240` test URLs).

---

## 1. Problem Statement & Objectives
Users routinely receive suspicious emails, SMS messages, and links, yet many detection tools rely on heavy cloud APIs or opaque black-box verdicts. SmartGuard AI addresses this by:
- Running **three independent, lightweight ML pipelines** locally on CPU within a `< 100 MB` project footprint.
- Providing **transparent explanations** that separate model feature contributions from rule-based indicators.
- Assigning **four triage risk levels** (`Low`, `Medium`, `High`, `Uncertain`) while explicitly surfacing uncertainty and model limitations.
- Maintaining **privacy-first SQLite history** without storing raw user messages or URLs.

---

## 2. Key Features
- **Independent Detection Engines:** Separate scikit-learn pipelines for Email, SMS, and URLs.
- **Strictly Local URL Analysis:** Uses `urllib.parse`, `ipaddress`, and `re` locally; submitted URLs are **never** visited, opened, or fetched.
- **Risk Assessment Engine:** Separates `model_confidence` from heuristic `risk_score` (`0–100`, not a calibrated probability).
- **Explainable AI:** Extracts real `LogisticRegression` feature contributions alongside observable rule indicators.
- **Privacy-First SQLite Storage:** Stores only scan metadata (`input_type`, `prediction`, `model_confidence`, `risk_score`, `risk_category`, `timestamp`) with optional `save_history: false` and one-click history deletion.
- **Cybersecurity Dashboard:** Dark-navy responsive web interface with Dashboard, Email/SMS/URL Scanners, Detection Results, Metadata-Only History, and Model Performance views.

---

## 3. Architecture & Workflow

```text
Frontend (HTML5 / CSS3 / Vanilla JS Dashboard)
    |
Flask Backend (app.py, app/__init__.py, app/routes.py)
    |
Detection Orchestrator (src/detection/orchestrator.py)
    |-- Email Detection Engine (TextPreprocessor + TF-IDF + Logistic Regression)
    |-- SMS Detection Engine   (TextPreprocessor + TF-IDF + Logistic Regression)
    |-- URL Detection Engine   (16 Local Lexical/Structural Features + StandardScaler + Logistic Regression)
    |
Risk Assessment Engine (src/intelligence/risk_engine.py)
Explainability Engine  (src/intelligence/explanation_engine.py)
    |
SQLite Local Storage (app/database.py — metadata only, no raw messages/URLs)
```

---

## 4. Technologies Used
- **Language:** Python 3.14
- **Machine Learning & Data:** `scikit-learn`, `pandas`, `numpy`, `joblib`
- **Backend & Database:** `Flask`, `SQLite` (`sqlite3`)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (zero external CDNs or frameworks)
- **Testing & Visualization:** `pytest`, `matplotlib`

---

## 5. Project Folder Structure

```text
SmartGuard-AI/
|-- datasets/                  # Balanced open-licensed CSV subsets (email, sms, urls)
|-- notebooks/                 # EDA notebooks (email, sms, url)
|-- models/                    # Saved .joblib pipelines and evaluation/analysis JSONs
|-- src/
|   |-- preprocessing/         # TextPreprocessor (Email & SMS)
|   |-- features/              # Local URLFeatureExtractor (16 features)
|   |-- detection/             # EmailDetector, SMSDetector, URLDetector, DetectionOrchestrator
|   |-- intelligence/          # RiskEngine and ExplanationEngine
|   |-- evaluation/            # Binary metrics & JSON reporting utilities
|-- app/
|   |-- __init__.py            # Flask app factory (loads models once at startup)
|   |-- routes.py              # REST API & UI routes
|   |-- database.py            # Parameterized SQLite persistence (metadata-only)
|   |-- templates/             # index.html dashboard
|   |-- static/                # style.css and app.js
|-- tests/                     # 42 automated pytest tests
|-- train.py                   # Reproducible model training & evaluation script
|-- app.py                     # Local Flask server entry point
|-- requirements.txt           # Runtime & test dependencies
|-- DATASET_SOURCES.md         # Dataset provenance, licenses, and model training notes
|-- .gitignore
|-- README.md
```

---

## 6. Installation & Running Locally

```bash
cd SmartGuard-AI
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

> **Dashboard Preview:** Static screenshot images are not bundled in the repository to keep storage minimal; start `python app.py` and open `http://127.0.0.1:5000` to view the dark-navy dashboard across desktop, tablet, and mobile viewports.

To run the full automated test suite:

```bash
pytest -v
```

---

## 7. API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the SmartGuard AI web dashboard |
| `GET` | `/api/health` | Backend, database, and model readiness status |
| `POST` | `/api/analyze/email` | Analyze `{"subject", "body", "sender?"}` |
| `POST` | `/api/analyze/sms` | Analyze `{"message"}` |
| `POST` | `/api/analyze/url` | Analyze `{"url"}` locally |
| `GET` | `/api/history` | Retrieve metadata-only history (`?limit=50&input_type=...`) |
| `DELETE` | `/api/history` | Clear all stored detection history |
| `POST` | `/api/feedback` | Submit feedback `{"detection_id", "feedback"}` |
| `GET` | `/api/metrics` | Retrieve stored evaluation metrics |

---

## 8. Dataset Sources & Licenses
See [DATASET_SOURCES.md](DATASET_SOURCES.md) for full provenance and attribution:
- **Email (`datasets/email.csv`, 1,500 rows):** `adamlouly/enron_spam_data` (Enron-Spam corpus, **Apache-2.0**)
- **SMS (`datasets/sms.csv`, 1,284 rows):** `ucirvine/sms_spam` (UCI SMS Spam Collection, **CC BY 4.0**)
- **URL (`datasets/urls.csv`, 1,600 rows):** `pirocheto/phishing-url` (**CC BY 4.0**)

---

## 9. Model Evaluation Results (Unseen Test Splits)

| Engine | Selected Model | Accuracy | Precision | Recall (Threat) | F1-Score |
| --- | --- | ---: | ---: | ---: | ---: |
| **Email** (`n=225`, `threshold=0.55`) | `LogisticRegression` | 0.9822 | 0.9909 | 0.9732 | 0.9820 |
| **SMS** (`n=193`) | `LogisticRegression` | 0.9637 | 0.9684 | 0.9583 | 0.9634 |
| **URL** (`n=240`) | `LogisticRegression` | 0.7083 | 0.7907 | **0.5667** | 0.6602 |

> **Email Classification Threshold:** `EmailDetector` uses a configurable `spam_threshold=0.55` (`DEFAULT_EMAIL_SPAM_THRESHOLD`), selected on the validation set to reduce false positives (`8 → 5` on validation, `3 → 1` on test) while preserving spam detection.

---

## 10. Performance Measurements
Measured locally on CPU (Python 3.14.4):
- **Model loading time (`DetectionOrchestrator`):** `53.72 ms`
- **Flask app startup time:** `125.70 ms`
- **Average endpoint response time:** Email `15.44 ms` | SMS `18.19 ms` | URL `9.97 ms`
- **Average SQLite history + summary query:** `3.68 ms`
- **Total project storage:** `~2.38 MB` (excluding caches; well under the `100 MB` target)

---

## 11. Privacy & Offline Processing
- **100% Offline:** Operates locally without external APIs, cloud services, or outbound URL fetching.
- **No Raw Content Persisted:** `detection_history` stores only metadata (`input_type`, `prediction`, `model_confidence`, `risk_score`, `risk_category`, `timestamp`).

---

## 12. Known Limitations & Future Improvements
- **Limited URL Phishing Recall:** Structural/lexical URL classification achieved `56.67%` test recall (`52` false negatives) and cannot guarantee protection against benign-looking or compromised-host phishing URLs.
- **HTTPS Is Not Safety:** `48.84%` of missed validation phishing URLs used `https://`.
- **No External Verification:** No DNS, WHOIS, SSL certificate, or SPF/DKIM/DMARC checks are performed.
- **Future Improvements:** Add character/path n-gram features, lexical entropy, homoglyph/brand-similarity heuristics, and optional user-controlled local blocklists.
