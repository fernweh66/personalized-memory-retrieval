"""Binary retrieval metrics, macro-averaged over requests."""
import math
from statistics import fmean

KEYS = ("mrr","hit1","hit3","recall3","ndcg3")

def evaluate(order, gold):
    if not gold or len(set(order))!=len(order) or not set(gold)<=set(order):
        raise ValueError("Need complete unique rankings and nonempty gold")
    ranks=[n for n,j in enumerate(order,1) if j in gold]
    dcg=sum(1/math.log2(n+1) for n in ranks if n<=3)
    ideal=sum(1/math.log2(n+1) for n in range(1,min(len(gold),3)+1))
    return dict(mrr=1/ranks[0],hit1=int(ranks[0]==1),hit3=int(ranks[0]<=3),
                recall3=sum(n<=3 for n in ranks)/len(gold),ndcg3=dcg/ideal)

def aggregate(records):
    return dict(n=len(records), hits3=sum(r["hit3"] for r in records),
                **{k:fmean(r[k] for r in records) for k in KEYS})
