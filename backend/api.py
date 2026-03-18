"""
FastAPI application — serves the best available model (BERT → LSTM → SVM).
Includes sentiment analysis via VADER.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pickle
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from preprocess import clean_text
from feature_extraction import load_vectorizer
from model import NaiveBayesModel, SVMModel, LSTMModel, BERTModel
from sentiment import analyze_sentiment

app = FastAPI(title="Fraud Guard Research API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE)

# ── Load artifacts ────────────────────────────────────────────────────────────
vectorizer     = None
svm_model      = None
lstm_model     = None
bert_model     = None
domain_data    = None
eval_results   = []
primary_model  = "none"

def _load():
    global vectorizer, svm_model, lstm_model, bert_model, domain_data, eval_results, primary_model

    vpath = os.path.join(BASE, 'vectorizer.pkl')
    vectorizer = load_vectorizer(vpath)

    svm_path = os.path.join(BASE, 'svm_model.pkl')
    if os.path.exists(svm_path):
        with open(svm_path, 'rb') as f:
            svm_model = pickle.load(f)
        primary_model = "SVM"
        print("SVM loaded.")

    lstm_path = os.path.join(BASE, 'lstm_model.pt')
    if os.path.exists(lstm_path):
        lstm_model = LSTMModel()
        lstm_model.load(lstm_path)
        primary_model = "LSTM"
        print("LSTM loaded.")

    bert_folder = os.path.join(BASE, 'bert_model')
    if os.path.exists(bert_folder):
        bert_model = BERTModel()
        bert_model.load(bert_folder)
        if bert_model._loaded:
            primary_model = "BERT"
            print("BERT loaded.")

    domain_path = os.path.join(BASE, 'domain_model.pkl')
    if os.path.exists(domain_path):
        with open(domain_path, 'rb') as f:
            domain_data = pickle.load(f)
        print("Domain classifier loaded.")

    eval_path = os.path.join(BASE, 'evaluation_results.pkl')
    if os.path.exists(eval_path):
        with open(eval_path, 'rb') as f:
            eval_results = pickle.load(f)

    print(f"Primary model: {primary_model}")

_load()

# ── Schema ────────────────────────────────────────────────────────────────────
class MessageRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    probability: float
    label: str
    risk_level: str
    domain: str
    sentiment: str
    sentiment_score: float
    primary_model: str
    explanation: str
    model_comparison: list

# ── Predict ───────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
async def predict(req: MessageRequest):
    if vectorizer is None:
        raise HTTPException(status_code=500, detail="Models not loaded. Run train_model.py first.")

    cleaned = clean_text(req.text)

    # ── Fraud probability
    prob_fraud = 0.5
    used_model = primary_model
    try:
        if primary_model == "BERT" and bert_model and bert_model._loaded:
            probs = bert_model.predict_proba([req.text])
            prob_fraud = float(probs[0][1])
        elif primary_model == "LSTM" and lstm_model:
            probs = lstm_model.predict_proba([cleaned])
            prob_fraud = float(probs[0][1])
        elif svm_model:
            used_model = "SVM"
            X = vectorizer.transform([cleaned])
            probs = svm_model.predict_proba(X)
            prob_fraud = float(probs[0][1])
    except Exception as e:
        print(f"Prediction error: {e}")

    label = "fraud" if prob_fraud > 0.5 else "legit"

    # ── Domain detection
    domain = "general"
    try:
        if domain_data and vectorizer:
            X = vectorizer.transform([cleaned])
            domain_probs = domain_data['clf'].predict_proba(X)
            domain_idx = int(np.argmax(domain_probs))
            domain = domain_data['domains'][domain_idx]
    except Exception:
        pass

    # ── Risk level
    if prob_fraud > 0.75:
        risk = "High"
    elif prob_fraud > 0.35:
        risk = "Medium"
    else:
        risk = "Low"

    # ── Sentiment
    sent = analyze_sentiment(req.text)

    # ── Explanation using TF-IDF keyword attribution
    keywords = []
    try:
        if vectorizer and svm_model:
            X = vectorizer.transform([cleaned])
            feat = vectorizer.get_feature_names_out()
            coef = svm_model.clf.calibrated_classifiers_[0].base_estimator.coef_[0] \
                   if hasattr(svm_model.clf, 'calibrated_classifiers_') else []
            if len(coef) > 0:
                contrib = X.toarray()[0] * coef
                top_idx = np.argsort(contrib)[-3:]
                keywords = [feat[i] for i in top_idx if contrib[i] > 0]
    except Exception:
        pass

    kw_str = f" Key signals: [{', '.join(keywords)}]." if keywords else ""
    explanation = (
        f"Primary model: {used_model}. "
        f"Domain detected: {domain.upper()}. "
        f"Sentiment: {sent['sentiment']} (score: {sent['score']:.2f}).{kw_str} "
        f"Fraud probability: {prob_fraud:.2f} → Risk: {risk}."
    )

    return PredictionResponse(
        probability=round(prob_fraud, 4),
        label=label,
        risk_level=risk,
        domain=domain,
        sentiment=sent['sentiment'],
        sentiment_score=sent['score'],
        primary_model=used_model,
        explanation=explanation,
        model_comparison=eval_results
    )

@app.get("/health")
async def health():
    return {"status": "ok", "primary_model": primary_model}

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    html_path = os.path.join(PROJECT_ROOT, 'index.html')
    if os.path.exists(html_path):
        with open(html_path, 'r', encoding='utf-8') as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Frontend not found. Open index.html directly.</h1>", status_code=404)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
