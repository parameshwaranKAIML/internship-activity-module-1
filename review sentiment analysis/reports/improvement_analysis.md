# Customer Review Sentiment Analysis — Phase 5 Improvement Analysis

- **Total Experiments Run:** `84` (validation split only; test split untouched)
- **Selection Metric:** Validation Macro F1-score

## 1. Baseline vs. Improved Validation Performance

| Metric | Phase 4 Baseline (LR) | Phase 5 Best Model | Change |
| --- | ---: | ---: | ---: |
| Accuracy | 0.5406 | 0.5406 | +0.0000 |
| Precision (macro) | 0.5433 | 0.5433 | -0.0000 |
| Recall (macro) | 0.5406 | 0.5406 | +0.0000 |
| **F1-score (macro)** | **0.5411** | **0.5411** | **+0.0000** |

## 2. Selected Best Configuration

- **Model Family:** `LogisticRegression`
- **Model Parameters:** `{"model_family": "LogisticRegression", "C": 1.0, "l1_ratio": 0.0, "regularization": "L2", "solver": "lbfgs", "class_weight": "balanced", "max_iter": 1000, "random_state": 42}`
- **TF-IDF Parameters:** `{"ngram_range": [1, 2], "max_features": 10000, "min_df": 2, "max_df": 0.95, "sublinear_tf": true}`
- **Vocabulary Size:** `9,284`

## 3. Class-Wise Performance (Best Model on Validation)

| Class | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: |
| negative | 0.4970 | 0.5533 | 0.5237 |
| neutral | 0.5765 | 0.5418 | 0.5586 |
| positive | 0.5563 | 0.5267 | 0.5411 |

```text
              precision    recall  f1-score   support

    negative     0.4970    0.5533    0.5237       300
     neutral     0.5765    0.5418    0.5586       299
    positive     0.5563    0.5267    0.5411       300

    accuracy                         0.5406       899
   macro avg     0.5433    0.5406    0.5411       899
weighted avg     0.5432    0.5406    0.5411       899
```

## 4. Top 10 Configurations by Validation Macro F1-Score

| Rank | Model | ngram_range | max_features | C | Regularization | alpha | Accuracy | Macro F1 |
| ---: | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | LogisticRegression | (1, 2) | 10000 | 1.0 | L2 | - | 0.5406 | 0.5411 |
| 2 | LogisticRegression | (1, 2) | 15000 | 1.0 | L2 | - | 0.5406 | 0.5411 |
| 3 | LogisticRegression | (1, 1) | 5000 | 1.0 | L2 | - | 0.5362 | 0.5365 |
| 4 | LogisticRegression | (1, 1) | 10000 | 1.0 | L2 | - | 0.5362 | 0.5365 |
| 5 | LogisticRegression | (1, 1) | 15000 | 1.0 | L2 | - | 0.5362 | 0.5365 |
| 6 | LogisticRegression | (1, 1) | 10000 | 5.0 | L1 | - | 0.5350 | 0.5348 |
| 7 | LogisticRegression | (1, 1) | 5000 | 5.0 | L1 | - | 0.5350 | 0.5348 |
| 8 | LogisticRegression | (1, 1) | 15000 | 5.0 | L1 | - | 0.5350 | 0.5348 |
| 9 | LogisticRegression | (1, 2) | 15000 | 5.0 | L2 | - | 0.5328 | 0.5334 |
| 10 | LogisticRegression | (1, 2) | 10000 | 5.0 | L2 | - | 0.5328 | 0.5334 |
