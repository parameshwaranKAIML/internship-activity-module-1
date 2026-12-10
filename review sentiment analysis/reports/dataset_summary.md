# Customer Review Sentiment Analysis — Dataset Summary Report

- **Source Dataset:** `jbeno/sentiment_merged`
- **Random Seed:** `42`
- **Total Records Collected:** `6,300`

## 1. Split Information & Saved Files

| Split | Raw Rows | Clean Rows | Collected Rows | Output File |
| --- | ---: | ---: | ---: | --- |
| train | 102,097 | 102,079 | 4,500 | `data/processed/train.csv` |
| validation | 5,421 | 5,420 | 900 | `data/processed/validation.csv` |
| test | 6,530 | 6,530 | 900 | `data/processed/test.csv` |

## 2. Class Distribution (Collected Splits)

| Split | positive | negative | neutral | Total |
| --- | ---: | ---: | ---: | ---: |
| train | 1,500 | 1,500 | 1,500 | 4,500 |
| validation | 300 | 300 | 300 | 900 |
| test | 300 | 300 | 300 | 900 |

## 3. Missing Values & Duplicate Counts (Raw vs. Cleaned)

| Split | Raw Missing (sentence/label) | Empty Sentences | Raw Duplicate Reviews | Removed Missing/Empty | Removed Duplicates |
| --- | --- | ---: | ---: | ---: | ---: |
| train | sentence=0, label=0 | 0 | 18 | 0 | 18 |
| validation | sentence=0, label=0 | 0 | 1 | 0 | 1 |
| test | sentence=0, label=0 | 0 | 0 | 0 | 0 |
