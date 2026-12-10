# SmartGuard AI — Dataset Sources & Provenance

This document records the original sources, licenses, download dates, redistribution terms, and training provenance for all datasets and model artifacts used in **SmartGuard AI**.

| Dataset File | Domain | Source Identifier | Original Source | License | Download Date | Subset Size | Class Distribution |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| `datasets/sms.csv` | SMS | `ucirvine/sms_spam` | [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | CC BY 4.0 | 2026-12-09 | 1,284 | `ham`: 642, `spam`: 642 |
| `datasets/email.csv` | Email | `adamlouly/enron_spam_data` | [Hugging Face (Enron-Spam corpus)](https://huggingface.co/datasets/adamlouly/enron_spam_data) | Apache-2.0 | 2026-12-09 | 1,500 | `legitimate`: 750, `spam`: 750 |
| `datasets/urls.csv` | URL | `pirocheto/phishing-url` | [Hugging Face (Phishing URL Dataset)](https://huggingface.co/datasets/pirocheto/phishing-url) | CC BY 4.0 | 2026-12-09 | 1,600 | `legitimate`: 800, `phishing`: 800 |

## Redistribution & Attribution
- All three source datasets carry permissive open licenses (**CC BY 4.0** and **Apache-2.0**) that permit redistribution of subsets with proper attribution.
- Original provenance and licenses are preserved above; no dataset labels or records were fabricated.

## Subset Preparation Details (Phase 1)
- Dropped rows with missing text/URL or label values, stripped whitespace, and removed exact duplicates prior to sampling.
- Sampled balanced subsets with fixed random seed `42` (`datasets` library was used only during initial download and is not required at runtime):
  - `sms.csv`: Mapped `0 -> ham`, `1 -> spam`; 642 `ham` + 642 `spam` (1,284 total).
  - `email.csv`: Mapped `0 -> legitimate`, `1 -> spam`; 750 `legitimate` + 750 `spam` (1,500 total).
  - `urls.csv`: Retained `url` and normalized `status` (`legitimate`, `phishing`) as `label`; 800 `legitimate` + 800 `phishing` (1,600 total).

## Model Artifact Provenance & Training Procedure
- `models/email_pipeline.joblib` (`89.07 KB`), `models/sms_pipeline.joblib` (`54.65 KB`), and `models/url_pipeline.joblib` (`1.36 KB`) were trained locally via `train.py` using `scikit-learn` (`random_state=42`, stratified 70% train / 15% validation / 15% test splits).
- Preprocessing and feature extraction were fit strictly on training splits; validation splits were used for model selection and calibration analysis (`models/phase5_analysis.json`), and test splits were evaluated once (`models/evaluation_results.json`).
