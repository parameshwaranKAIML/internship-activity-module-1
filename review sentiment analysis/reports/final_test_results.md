# Customer Review Sentiment Analysis — Phase 6 Final Test Results

## 1. Evaluation Scope & Frozen Model Configuration

- **Test Dataset:** `data/preprocessed/test.csv` (`899` samples; untouched during training/tuning)
- **Model Family:** `LogisticRegression`
- **Model Parameters:** `{"model_family": "LogisticRegression", "C": 1.0, "l1_ratio": 0.0, "regularization": "L2", "solver": "lbfgs", "class_weight": "balanced", "max_iter": 1000, "random_state": 42}`
- **TF-IDF Parameters:** `{"ngram_range": [1, 2], "max_features": 10000, "min_df": 2, "max_df": 0.95, "sublinear_tf": true}`
- **Label Order:** `['negative', 'neutral', 'positive']`
- **Correct Predictions:** `501 / 899` (`55.73%`)
- **Misclassified Samples:** `398 / 899` (`44.27%`)

## 2. Final Test Metrics

### Overall Metrics

| Metric | Test Score |
| --- | ---: |
| Accuracy | 0.5573 |
| Precision (macro) | 0.5622 |
| Recall (macro) | 0.5572 |
| **F1-score (macro)** | **0.5575** |

### Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| negative | 0.5085 | 0.6000 | 0.5505 | 300 |
| neutral | 0.5932 | 0.5217 | 0.5552 | 299 |
| positive | 0.5851 | 0.5500 | 0.5670 | 300 |

```text
              precision    recall  f1-score   support

    negative     0.5085    0.6000    0.5505       300
     neutral     0.5932    0.5217    0.5552       299
    positive     0.5851    0.5500    0.5670       300

    accuracy                         0.5573       899
   macro avg     0.5622    0.5572    0.5575       899
weighted avg     0.5622    0.5573    0.5575       899
```

### Confusion Matrix (Rows = Actual, Columns = Predicted)

| Actual \ Predicted | negative | neutral | positive |
| --- | ---: | ---: | ---: |
| **negative** | 180 | 58 | 62 |
| **neutral** | 88 | 156 | 55 |
| **positive** | 86 | 49 | 165 |

## 3. Sample Predictions (15 Stratified Examples)

| # | Row Index | Sentence | Actual | Predicted | Correct |
| ---: | ---: | --- | --- | --- | :---: |
| 1 | 580 | I overheard a few people say they would never stay at the Westin again because of the parking situation. | negative | negative | Yes |
| 2 | 811 | Even though they messed up the order. | negative | negative | Yes |
| 3 | 408 | Safe Conduct , however ambitious and well-intentioned , fails to hit the entertainment bull 's - eye . | negative | neutral | No |
| 4 | 33 | A sermonizing and lifeless paean to teenage dullards . | negative | positive | No |
| 5 | 705 | A benign but forgettable sci-fi diversion . | negative | negative | Yes |
| 6 | 843 | I had been excited to try this place after seeing it on New Day Cleveland on Cinco de Mayo. | neutral | neutral | Yes |
| 7 | 793 | We don't listen to what he is saying on the speaker. | neutral | neutral | Yes |
| 8 | 553 | When my friend's parents returned from Pakistan, I was given a handmade silk dress with crystals sown in by hand. | neutral | neutral | Yes |
| 9 | 34 | I walked up to the door and there were about five guys standing there. | neutral | negative | No |
| 10 | 271 | I called another restaurant for takeout. | neutral | neutral | Yes |
| 11 | 597 | This joint deserves support of a blind faith try. | positive | positive | Yes |
| 12 | 794 | I was actually charged less than what was quoted. | positive | positive | Yes |
| 13 | 451 | It didn't need any modifications and it worked in seconds. | positive | neutral | No |
| 14 | 16 | It 's one of the saddest films I have ever seen that still manages to be uplifting but not overly sentimental . | positive | negative | No |
| 15 | 685 | Must be seen to be believed . | positive | neutral | No |

## 4. Misclassified Examples & Error Analysis

### Confusion Pair Breakdown

| Actual Label | Predicted Label | Count | Share of All Errors |
| --- | --- | ---: | ---: |
| neutral | negative | 88 | 22.11% |
| positive | negative | 86 | 21.61% |
| negative | positive | 62 | 15.58% |
| negative | neutral | 58 | 14.57% |
| neutral | positive | 55 | 13.82% |
| positive | neutral | 49 | 12.31% |

### Representative Misclassified Examples

| Row Index | Sentence | Actual | Predicted |
| ---: | --- | --- | --- |
| 758 | I normally eat meat and I like it, I just didn't feel like it this morning! | neutral | negative |
| 1 | The Thirsty Beaver is a restaurant I have never been to but I will go someday most likely. | neutral | negative |
| 799 | The film is faithful to what one presumes are the book 's twin premises -- that we become who we are on the backs of our parents , but we... | positive | negative |
| 7 | Not even a spec of dust could I detect. | positive | negative |
| 745 | It's actually kind of scary. | negative | positive |
| 813 | FEES, FEES, AND MORE FEES! | negative | positive |
| 11 | It's so dark, one can barely read the menu, much less notice that I have morphed into the Grimace after my second vodka tonic. | negative | neutral |
| 76 | Do we really need a 77-minute film to tell us exactly why a romantic relationship between a 15-year-old boy and a 40-year-old woman does ... | negative | neutral |

### Common Classification Mistakes

1. **Boundary Confusion with `neutral`:** The largest error modes are `neutral -> negative` (88 errors) and `positive -> negative` (86 errors). Reviews with factual or hedged phrasing (e.g., "not bad", "expected more", or mixed praise and complaints) lack strong polar unigrams/bigrams and frequently cross the `neutral` decision boundary.
2. **Bag-of-Ngrams Blindness to Long-Range Negation & Contrast:** TF-IDF unigrams/bigrams capture local negation (e.g., "not good") but struggle when negation or contrast spans across clauses ("I wanted to love it, but..."), causing positive words in the sentence to outweigh the negative conclusion.
3. **Adversarial & Subtle Phrasing (DynaSent):** The dataset includes linguistically challenging reviews crafted to fool surface-level lexical models (irony, understatement, comparative expectations), which linear TF-IDF models cannot resolve without deeper syntactic/semantic context.

## 5. Validation vs. Final Test Performance Comparison

| Metric | Validation (`best_config.json`) | Final Test | Difference (Test - Val) |
| --- | ---: | ---: | ---: |
| Accuracy | 0.5406 | 0.5573 | +0.0167 |
| Precision (macro) | 0.5433 | 0.5622 | +0.0189 |
| Recall (macro) | 0.5406 | 0.5572 | +0.0166 |
| **F1-score (macro)** | **0.5411** | **0.5575** | **+0.0164** |

### Per-Class F1 Comparison

| Class | Validation F1 | Test F1 | Difference (Test - Val) |
| --- | ---: | ---: | ---: |
| negative | 0.5237 | 0.5505 | +0.0268 |
| neutral | 0.5586 | 0.5552 | -0.0034 |
| positive | 0.5411 | 0.5670 | +0.0259 |

### Reasons for Validation vs. Test Differences

- **Overall Generalization Gap (`+0.0164` Macro F1):** A modest shift between validation and test is expected when evaluating a frozen model on an unseen split.
- **Vocabulary & Out-of-Vocabulary (OOV) Drift:** The TF-IDF vectorizer uses a fixed 10,000-feature vocabulary learned strictly on the training split; unseen domain-specific terms, proper nouns, or rare bigrams in `test.csv` are ignored.
- **Split Variance & Adversarial Composition:** Validation was used for model selection across 44 configurations, which can introduce slight optimistic selection bias, alongside natural sampling variance in how subtle/adversarial DynaSent examples are distributed between validation and test.
