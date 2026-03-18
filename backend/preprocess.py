import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for pkg in [('corpora/stopwords', 'stopwords'), ('corpora/wordnet', 'wordnet'), ('corpora/omw-1.4', 'omw-1.4')]:
    try:
        nltk.data.find(pkg[0])
    except LookupError:
        nltk.download(pkg[1], quiet=True)

_LEMMATIZER = WordNetLemmatizer()
_STOP_WORDS = set(stopwords.words('english'))

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    tokens = text.split()
    cleaned = [_LEMMATIZER.lemmatize(t) for t in tokens if t not in _STOP_WORDS]
    return " ".join(cleaned).strip()
