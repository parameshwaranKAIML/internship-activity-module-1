"""Diagnostic investigation for Email False Positives in SmartGuard AI.

Read-only diagnostic script: does NOT modify datasets or trained models.
Reproduces the exact 70/15/15 stratified split (random_state=42) from train.py
to inspect training keyword representation, test-split FP/FN & FPR, synthetic
hard-negative behavior, and validation-only threshold sensitivity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.detection.orchestrator import DetectionOrchestrator
from src.preprocessing.text_preprocessor import combine_email_fields

SEED = 42
PROMO_KEYWORDS = ("free", "offer", "bonus", "exclusive", "limited time", "internship", "workshop")

HARD_NEGATIVES: List[Dict[str, str]] = [
    {
        "name": "College Internship Announcement",
        "subject": "Exclusive Summer Internship Offer - Free Workshop & Stipend Bonus",
        "sender": "careers@university.edu",
        "body": (
            "Dear Students, our Computer Science department has an exclusive "
            "internship offer with a leading local partner for a limited time. "
            "Attendance at the orientation workshop is free, and selected interns "
            "receive a relocation bonus. Apply via the university career portal."
        ),
    },
    {
        "name": "HR Job Offer with Signing Bonus",
        "subject": "Official Employment Offer and Signing Bonus Details",
        "sender": "hr@techcorp.example.com",
        "body": (
            "We are pleased to extend a formal job offer for the Junior Data "
            "Analyst position. This offer includes a $2,000 signing bonus and "
            "remains open for a limited time until Friday at 5:00 PM."
        ),
    },
    {
        "name": "University Free Seminar",
        "subject": "Free AI Ethics Seminar - Limited Time Registration",
        "sender": "events@college.edu",
        "body": (
            "Join our faculty panel for a free seminar on responsible AI. "
            "Seating is exclusive to enrolled students for a limited time before "
            "public registration opens."
        ),
    },
    {
        "name": "Campus Library Database Access",
        "subject": "Exclusive Library Resource Offer for Thesis Students",
        "sender": "library@university.edu",
        "body": (
            "Graduate students now have free access to the IEEE archive as part "
            "of our semester offer. As a bonus, workshops on citation tools are "
            "available this week."
        ),
    },
    {
        "name": "Academic Conference Early Bird",
        "subject": "Limited Time Student Discount Offer for Annual Symposium",
        "sender": "committee@symposium.org",
        "body": (
            "Undergraduate presenters receive free registration plus an exclusive "
            "poster session slot. Please submit your abstract before the deadline."
        ),
    },
]


def main() -> None:
    df = pd.read_csv("datasets/email.csv")
    X = df["text"].astype(str)
    y = df["label"].astype(str)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    pipeline = joblib.load("models/email_pipeline.joblib")
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["classifier"]
    vocab = tfidf.vocabulary_
    coefs = clf.coef_[0]

    print("=== 1. MODEL COEFFICIENTS FOR PROMOTIONAL / ACADEMIC TOKENS ===")
    for tok in PROMO_KEYWORDS:
        idx = vocab.get(tok)
        weight = f"{coefs[idx]:+.4f}" if idx is not None else "NOT_IN_VOCAB"
        print(f"  {tok:<15}: {weight}")

    print("\n=== 2. TRAINING SET KEYWORD REPRESENTATION (n=1050) ===")
    train_df = pd.DataFrame({"text": X_train.str.lower(), "label": y_train})
    for kw in PROMO_KEYWORDS:
        legit_cnt = int(train_df[train_df["label"] == "legitimate"]["text"].str.contains(kw, regex=False).sum())
        spam_cnt = int(train_df[train_df["label"] == "spam"]["text"].str.contains(kw, regex=False).sum())
        print(f"  {kw:<15}: legitimate={legit_cnt:3d}/525 | spam={spam_cnt:3d}/525")

    print("\n=== 3. EXISTING TEST SPLIT EVALUATION (n=225) ===")
    test_preds = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, test_preds, labels=["legitimate", "spam"])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn)
    print(f"  Accuracy : {(tp + tn) / len(y_test):.4f}")
    print(f"  Precision: {precision_score(y_test, test_preds, pos_label='spam'):.4f}")
    print(f"  Recall   : {recall_score(y_test, test_preds, pos_label='spam'):.4f}")
    print(f"  F1-score : {f1_score(y_test, test_preds, pos_label='spam'):.4f}")
    print(f"  FPR      : {fpr:.4f} ({fp}/{fp + tn})")
    print(f"  CM       : [[{tn}, {fp}], [{fn}, {tp}]]")

    print("\n  Test False Positives (actual=legitimate, predicted=spam):")
    for idx_row, (txt, true_lbl, pred_lbl) in enumerate(zip(X_test, y_test, test_preds)):
        if true_lbl == "legitimate" and pred_lbl == "spam":
            print(f"    FP: {txt[:140]!r}...")

    print("\n=== 4. SYNTHETIC HARD-NEGATIVE TEST EXAMPLES ===")
    orch = DetectionOrchestrator()
    for ex in HARD_NEGATIVES:
        res = orch.analyze_email(subject=ex["subject"], body=ex["body"], sender=ex["sender"])
        print(
            f"  {ex['name']:<34} | pred={res['prediction']:<10} | "
            f"conf={res['model_confidence']:.4f} | risk={res['risk_level']} ({res['risk_score']:.1f})"
        )

    print("\n=== 5. VALIDATION-ONLY THRESHOLD SENSITIVITY (n=225) ===")
    val_probs = pipeline.predict_proba(X_val)[:, list(clf.classes_).index("spam")]
    y_val_bin = (y_val == "spam").astype(int).to_numpy()
    for thresh in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        preds_bin = (val_probs >= thresh).astype(int)
        v_tn, v_fp, v_fn, v_tp = confusion_matrix(y_val_bin, preds_bin, labels=[0, 1]).ravel()
        v_fpr = v_fp / (v_fp + v_tn)
        v_prec = precision_score(y_val_bin, preds_bin, zero_division=0)
        v_rec = recall_score(y_val_bin, preds_bin, zero_division=0)
        v_f1 = f1_score(y_val_bin, preds_bin, zero_division=0)
        print(
            f"  thresh={thresh:.2f} | prec={v_prec:.4f} | rec={v_rec:.4f} | "
            f"f1={v_f1:.4f} | FPR={v_fpr:.4f} (FP={v_fp}, FN={v_fn})"
        )


if __name__ == "__main__":
    main()
