import json
from pathlib import Path
from joblib import load
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity
from config import TFIDF_PATH, TFIDF_MTX_PATH, DOCS_PATH

class Retriever:
    def __init__(self):
        self.vec = load(TFIDF_PATH)
        self.X = load_npz(TFIDF_MTX_PATH)
        self.docs = json.load(open(DOCS_PATH)) if Path(DOCS_PATH).exists() else []

    def search(self, query: str, k=5):
        if not self.docs:
            return []
        qv = self.vec.transform([query])
        sims = cosine_similarity(qv, self.X)[0]
        idx = sims.argsort()[::-1][:k]
        res = []
        for i in idx:
            d = self.docs[i]
            snippet = d.get('text','')[:400]
            res.append({'doc_id': d.get('doc_id'), 'type': d.get('type'), 'score': float(sims[i]), 'snippet': snippet})
        return res
