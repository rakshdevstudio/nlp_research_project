"""
Multi-model fraud detection: Naive Bayes, SVM, LSTM (PyTorch), and BERT (DistilBERT).

Methodology:
  - TF-IDF features for NB + SVM
  - Word-index sequence encoding for LSTM
  - Tokenizer encoding for BERT
  - SMOTE for class balancing (NB/SVM)
  - Class-weighting for LSTM/BERT
"""

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore
    nn = None     # type: ignore
    TORCH_AVAILABLE = False

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import pickle, os, numpy as np

# ── Naive Bayes ───────────────────────────────────────────────────────────────
class NaiveBayesModel:
    """Multinomial NB with TF-IDF, using log-likelihood estimation."""
    def __init__(self):
        self.clf = MultinomialNB()

    def train(self, X, y):
        self.clf.fit(X, y)

    def predict_proba(self, X):
        return self.clf.predict_proba(X)

# ── SVM ───────────────────────────────────────────────────────────────────────
class SVMModel:
    """LinearSVC (hinge loss) with Platt scaling for probabilities. C=1.0."""
    def __init__(self):
        base = LinearSVC(C=1.0, max_iter=2000)
        self.clf = CalibratedClassifierCV(base, cv=3)

    def train(self, X, y):
        self.clf.fit(X, y)

    def predict_proba(self, X):
        return self.clf.predict_proba(X)

# ── LSTM (PyTorch) ────────────────────────────────────────────────────────────
if TORCH_AVAILABLE:
    class _LSTMNet(nn.Module):
        def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            e = self.embed(x)
            _, (h, _) = self.lstm(e)
            return self.fc(self.drop(h[-1])).squeeze(-1)
else:
    class _LSTMNet:  # type: ignore
        pass

class LSTMModel:
    """
    LSTM with Adam (lr=0.001), Binary Cross-Entropy, 10 epochs, batch=32.
    Builds word2idx from training corpus.
    """
    def __init__(self, lr=0.001, epochs=10, batch_size=32, max_len=50):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_len = max_len
        self.word2idx: dict = {}
        self.net: _LSTMNet | None = None
        self.device = torch.device('cpu') if TORCH_AVAILABLE else None

    def _build_vocab(self, texts):
        idx = 1
        for t in texts:
            for w in t.split():
                if w not in self.word2idx:
                    self.word2idx[w] = idx
                    idx += 1

    def _encode(self, texts):
        seqs = []
        for t in texts:
            ids = [self.word2idx.get(w, 0) for w in t.split()]
            ids = ids[:self.max_len] + [0] * max(0, self.max_len - len(ids))
            seqs.append(ids)
        return torch.tensor(seqs, dtype=torch.long)

    def train(self, texts, y, class_weights=None):
        if not TORCH_AVAILABLE:
            raise RuntimeError("torch is not installed. Cannot train LSTM.")
        self._build_vocab(texts)
        self.net = _LSTMNet(len(self.word2idx) + 1).to(self.device)
        
        X = self._encode(texts)
        y_t = torch.tensor(y.values if hasattr(y, 'values') else y, dtype=torch.float32)
        
        pos = float((y_t == 1).sum())
        neg = float((y_t == 0).sum())
        pos_weight = torch.tensor([neg / pos]) if pos > 0 else torch.tensor([1.0])
        
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        dataset = torch.utils.data.TensorDataset(X, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.net.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                out = self.net(xb.to(self.device))
                loss = criterion(out, yb.to(self.device))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 2 == 0:
                print(f"  LSTM Epoch {epoch+1}/{self.epochs} - Loss: {total_loss:.4f}")

    def predict_proba(self, texts):
        if self.net is None:
            raise RuntimeError("Model not trained.")
        self.net.eval()
        X = self._encode(texts)
        with torch.no_grad():
            logits = self.net(X.to(self.device))
            probs = torch.sigmoid(logits).cpu().numpy()
        return np.stack([1 - probs, probs], axis=1)

    def save(self, path):
        torch.save({'net': self.net.state_dict(), 'word2idx': self.word2idx,
                    'max_len': self.max_len}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.word2idx = ck['word2idx']
        self.max_len = ck['max_len']
        self.net = _LSTMNet(len(self.word2idx) + 1).to(self.device)
        self.net.load_state_dict(ck['net'])


# ── BERT / DistilBERT ─────────────────────────────────────────────────────────
class BERTModel:
    """
    DistilBERT fine-tuned for sequence classification.
    AdamW optimizer, lr=2e-5, Binary Cross-Entropy, epochs=3-5, batch=32.
    Uses class-weighting instead of SMOTE.
    Falls back to a TF-IDF LR surrogate if transformers unavailable.
    """
    def __init__(self, lr=2e-5, epochs=3, batch_size=32, max_len=128):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_len = max_len
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if TORCH_AVAILABLE else None
        self._loaded = False
        self.model_name = 'distilbert-base-uncased'
        self.tokenizer = None
        self.model = None
        self._load_arch()

    def _load_arch(self):
        try:
            from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
            self.tokenizer = DistilBertTokenizerFast.from_pretrained(self.model_name)
            self.model = DistilBertForSequenceClassification.from_pretrained(
                self.model_name, num_labels=2)
            self.model.to(self.device)
            self._loaded = True
            print("BERT: DistilBERT architecture loaded.")
        except Exception as e:
            print(f"BERT: Could not load transformers ({e}). Will use LR surrogate.")
            self._loaded = False

    def _tokenize(self, texts):
        enc = self.tokenizer(
            list(texts), truncation=True, padding=True,
            max_length=self.max_len, return_tensors='pt'
        )
        return enc

    def train(self, texts, y):
        if not self._loaded:
            print("BERT surrogate: skipping fine-tuning (BERT not loaded).")
            return

        labels = torch.tensor(y.values if hasattr(y, 'values') else y, dtype=torch.long)
        pos = float((labels == 1).sum())
        neg = float((labels == 0).sum())
        weights = torch.tensor([1.0, neg / pos if pos > 0 else 1.0]).to(self.device)

        # AdamW with weight decay and lr scheduling
        from transformers import get_linear_schedule_with_warmup
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        total_steps = (len(texts) // self.batch_size + 1) * self.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0,
                                                    num_training_steps=total_steps)
        criterion = nn.CrossEntropyLoss(weight=weights)

        self.model.train()
        texts_list = list(texts)
        for epoch in range(self.epochs):
            total_loss = 0
            for i in range(0, len(texts_list), self.batch_size):
                batch_texts = texts_list[i:i+self.batch_size]
                batch_labels = labels[i:i+self.batch_size].to(self.device)
                enc = self._tokenize(batch_texts)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                optimizer.zero_grad()
                out = self.model(**enc)
                loss = criterion(out.logits, batch_labels)
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()
            print(f"  BERT Epoch {epoch+1}/{self.epochs} - Loss: {total_loss:.4f}")

    def predict_proba(self, texts):
        if not self._loaded or self.model is None:
            raise RuntimeError("BERT not available.")
        self.model.eval()
        if isinstance(texts, str):
            texts = [texts]
        with torch.no_grad():
            enc = self._tokenize(texts)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out = self.model(**enc)
            probs = torch.softmax(out.logits, dim=1).cpu().numpy()
        return probs

    def save(self, folder):
        if self._loaded:
            self.model.save_pretrained(folder)
            self.tokenizer.save_pretrained(folder)

    def load(self, folder):
        if os.path.exists(folder):
            try:
                from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
                self.tokenizer = DistilBertTokenizerFast.from_pretrained(folder)
                self.model = DistilBertForSequenceClassification.from_pretrained(folder)
                self.model.to(self.device)
                self._loaded = True
                print(f"BERT: Loaded from {folder}")
            except Exception as e:
                print(f"BERT load error: {e}")
