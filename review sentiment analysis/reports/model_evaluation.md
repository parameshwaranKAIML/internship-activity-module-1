# Customer Review Sentiment Analysis — Validation Model Evaluation

- **Selection Criterion:** Macro F1-score on validation set
- **Best Model:** `Logistic Regression` (Macro F1 = `0.5411`, Accuracy = `0.5406`)
- **Label Order:** `['negative', 'neutral', 'positive']`

## 1. Validation Comparison Summary

| Model | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) | Warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.5406 | 0.5433 | 0.5406 | 0.5411 | 0 |
| Linear SVM | 0.5217 | 0.5234 | 0.5217 | 0.5221 | 0 |
| Multinomial Naive Bayes | 0.5128 | 0.5179 | 0.5127 | 0.5121 | 0 |

## 2. Per-Model Classification Reports & Confusion Matrices

### Logistic Regression

```text
              precision    recall  f1-score   support

    negative     0.4970    0.5533    0.5237       300
     neutral     0.5765    0.5418    0.5586       299
    positive     0.5563    0.5267    0.5411       300

    accuracy                         0.5406       899
   macro avg     0.5433    0.5406    0.5411       899
weighted avg     0.5432    0.5406    0.5411       899
```

**Confusion Matrix:**

| True \ Pred | negative | neutral | positive |
| --- | ---: | ---: | ---: |
| **negative** | 166 | 60 | 74 |
| **neutral** | 85 | 162 | 52 |
| **positive** | 83 | 59 | 158 |

### Linear SVM

```text
              precision    recall  f1-score   support

    negative     0.4892    0.5300    0.5088       300
     neutral     0.5623    0.5284    0.5448       299
    positive     0.5188    0.5067    0.5126       300

    accuracy                         0.5217       899
   macro avg     0.5234    0.5217    0.5221       899
weighted avg     0.5234    0.5217    0.5221       899
```

**Confusion Matrix:**

| True \ Pred | negative | neutral | positive |
| --- | ---: | ---: | ---: |
| **negative** | 159 | 61 | 80 |
| **neutral** | 80 | 158 | 61 |
| **positive** | 86 | 62 | 152 |

### Multinomial Naive Bayes

```text
              precision    recall  f1-score   support

    negative     0.4743    0.5833    0.5232       300
     neutral     0.5433    0.4615    0.4991       299
    positive     0.5362    0.4933    0.5139       300

    accuracy                         0.5128       899
   macro avg     0.5179    0.5127    0.5121       899
weighted avg     0.5179    0.5128    0.5121       899
```

**Confusion Matrix:**

| True \ Pred | negative | neutral | positive |
| --- | ---: | ---: | ---: |
| **negative** | 175 | 55 | 70 |
| **neutral** | 103 | 138 | 58 |
| **positive** | 91 | 61 | 148 |

