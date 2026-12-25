"""One BM25 index per request. Only query and user utterances are visible."""
import hashlib
import re
import numpy as np
from rank_bm25 import BM25Okapi

PARAMS = {"k1":1.5, "b":0.75, "epsilon":0.25}

def tokens(text):
    return re.findall(r"[a-z0-9]+", text.casefold())

def rank(query, memories):
    texts=["\n".join(m["content"] for m in h["messages"] if m["role"]=="user")
           for h in memories]
    corpus=[tokens(t) for t in texts]
    if not all(corpus):
        raise ValueError("Missing user text")
    scores=BM25Okapi(corpus,**PARAMS).get_scores(tokens(query))
    if not np.all(np.isfinite(scores)):
        raise ValueError("Nonfinite BM25 result")
    # Content-based tie-break avoids a systematic preference for old or new sessions.
    order=sorted(range(len(texts)),key=lambda k:(
        -scores[k],hashlib.sha256(texts[k].encode()).digest()))
    return [(memories[k]["position"],float(scores[k])) for k in order]
