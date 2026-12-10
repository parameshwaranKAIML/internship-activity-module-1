# Sentiment Analysis Flask Backend

A lightweight Flask REST API for predicting customer review sentiment (`negative`, `neutral`, `positive`) using the trained TF-IDF + Logistic Regression model in `models/final/` and the preprocessing pipeline from `preprocess_data.py`.

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

## 2. Start the Flask Server

Option A — Run directly with Python:

```bash
python app.py
```

Option B — Run with the Flask CLI:

```bash
flask --app app run
```

By default, the server listens on `http://127.0.0.1:5000`.

## 3. API Endpoints

### `GET /api/health`

Returns service readiness, artifact status, and model metadata.

**curl:**

```bash
curl http://127.0.0.1:5000/api/health
```

**PowerShell:**

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/health" -Method Get
```

Example response:

```json
{
  "model_info": {
    "label_order": ["negative", "neutral", "positive"],
    "model_family": "LogisticRegression",
    "selection_metric": "validation_macro_f1"
  },
  "model_loaded": true,
  "status": "ok",
  "vectorizer_loaded": true
}
```

### `POST /api/predict`

Predicts the sentiment of a customer review.

Request body:

```json
{
  "review": "The product quality is amazing and delivery was super fast!"
}
```

**curl:**

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d "{\"review\": \"The product quality is amazing and delivery was super fast!\"}"
```

**PowerShell:**

```powershell
$body = @{ review = "The product quality is amazing and delivery was super fast!" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/predict" -Method Post -ContentType "application/json" -Body $body
```

Example response:

```json
{
  "cleaned_text": "the product quality is amazing and delivery was super fast",
  "probabilities": {
    "negative": 0.0521,
    "neutral": 0.1489,
    "positive": 0.799
  },
  "review": "The product quality is amazing and delivery was super fast!",
  "sentiment": "positive"
}
```

Invalid inputs (missing JSON body, missing `review`, non-string `review`, empty string, or text that becomes empty after preprocessing such as only URLs/symbols) return HTTP `400` with an `{"error": "..."}` payload.
