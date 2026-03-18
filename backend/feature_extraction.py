from sklearn.feature_extraction.text import TfidfVectorizer
import pickle, os

def get_tfidf_features(texts, save_path=None):
    v = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    X = v.fit_transform(texts)
    if save_path:
        with open(save_path, 'wb') as f:
            pickle.dump(v, f)
    return X, v

def load_vectorizer(path):
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    return None
