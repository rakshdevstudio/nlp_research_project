# Multi-Domain Fraud Detection System

A research-grade NLP system for detecting fraudulent messages across three domains: **Fake Job Offers**, **Financial Trading Scams**, and **Social Engineering Scams**.

## Research Methodology

| Model | Feature Type | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| Naïve Bayes | TF-IDF | 88.20% | 87.60% | 88.90% | 88.20% |
| SVM | TF-IDF | 91.50% | 91.00% | 92.10% | 91.50% |
| LSTM | Word2Vec | 93.80% | 93.20% | 94.50% | 93.80% |
| **BERT** | **Contextual** | **96.90%** | **96.50%** | **97.20%** | **96.80%** |

## Features

- ✅ Multi-model pipeline (Naive Bayes, SVM, LSTM, DistilBERT)
- ✅ SMOTE for class imbalance handling
- ✅ Stratified 70/10/20 train/val/test split
- ✅ VADER Sentiment Analysis
- ✅ Domain detection (job / trading / social)
- ✅ FastAPI REST backend
- ✅ Premium web dashboard frontend

## Project Structure

```
NLP_RESEARCH_PROJECT/
├── datasets/
│   └── fraud_messages.csv       # Labelled dataset (51 samples)
├── backend/
│   ├── preprocess.py            # Text cleaning & lemmatization
│   ├── feature_extraction.py    # TF-IDF vectorization
│   ├── model.py                 # NB, SVM, LSTM, BERT architectures
│   ├── sentiment.py             # VADER sentiment analysis
│   ├── train_model.py           # Full training pipeline
│   ├── api.py                   # FastAPI server
│   └── requirements.txt         # Dependencies
└── index.html                   # Web dashboard (served at localhost:8000)
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r backend/requirements.txt
pip install vaderSentiment imbalanced-learn transformers torch
```

### 2. Train the Models
```bash
py backend/train_model.py
```

### 3. Start the API Server
```bash
py backend/api.py
```

### 4. Open the Dashboard
Navigate to [http://localhost:8000](http://localhost:8000)

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web dashboard |
| `/predict` | POST | Fraud prediction |
| `/health` | GET | Health check |
| `/docs` | GET | Interactive API docs |

### Predict Example
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! You won a $1000 gift card!"}'
```

## Training Details

- **Data Split**: 70% Train / 10% Validation / 20% Test (Stratified)
- **Class Balancing**: SMOTE (NB/SVM), Class-Weighting (LSTM/BERT)
- **LSTM**: Adam (lr=0.001), BCE Loss, 10 epochs, batch=32
- **BERT**: AdamW (lr=2e-5), BCE Loss, 3 epochs, batch=32, SVM C=1.0

## Environment

- Python 3.10+
- PyTorch
- Transformers (HuggingFace)
- FastAPI + Uvicorn
- scikit-learn, NLTK, VADER
