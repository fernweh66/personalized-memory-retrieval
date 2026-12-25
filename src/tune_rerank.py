"""Select coefficients exclusively from dev, then freeze for evaluation."""
from itertools import product
from hashlib import sha256
from pathlib import Path
import json
from . import dense, rerank as rr
from .dataset import load_rows, retrieval_input, make_splits, REPORTS
from .evaluation import evaluate,aggregate
from .relevance import label

OUT=REPORTS/"phase4"
WEIGHTS=(.01,.025,.05,.10,.20,.40,.80,1.6,3.2)
SCALES=(1,3,6,12,24)
def fingerprint():
    return sha256(Path(rr.__file__).read_bytes()).hexdigest()

def tune(dev,emb,scale,methods):
    examples=[]
    for row in dev:
        x=retrieval_input(row)
        fs=rr.features(x['query'],x['memories'],emb,scale)
        gold={j for j,h in enumerate(row['prior_interactions'],1) if label(row,h)=='match'}
        examples.append((fs,gold))
    selected={}
    trials={}
    for method in methods:
        alphas=(0.,) if method==rr.TIME else WEIGHTS
        betas=(0.,) if method==rr.CONTEXT else WEIGHTS
        candidates=[]
        for a,b in product(alphas,betas):
            stats=aggregate([evaluate([j for j,_ in rr.rank(fs,method,a,b)],gold)
                             for fs,gold in examples])
            candidates.append(dict(alpha=a,beta=b,**stats))
        # Primary metric is nDCG@3. Resolve ties by MRR, then smaller total weight.
        best=max(candidates,key=lambda r:(r["ndcg3"],r["mrr"],-r["alpha"]-r["beta"]))
        selected[method]={k:best[k] for k in ("alpha","beta")}
        trials[method]=candidates
        print(scale,method,best)
    return selected,trials

def main():
    rows=load_rows()
    dev=make_splits(rows)["dev"]
    # Cache contains per-text embeddings. No corpus-level statistics are fitted.
    emb,meta=dense.vectors([retrieval_input(r) for r in rows])
    data=[rows[i] for i in dev]
    # All context variants share the same scale, chosen without the time feature.
    scale_trials={s:tune(data,emb,s,[rr.CONTEXT])[1][rr.CONTEXT] for s in SCALES}
    scale=max(SCALES,key=lambda s:max((r["ndcg3"],r["mrr"]) for r in scale_trials[s]))
    selected,trials=tune(data,emb,scale,rr.VARIANTS)
    info=dict(split="dev",rows=dev,model=meta,rerank_sha256=fingerprint(),
              decay=rr.DECAY,scale=scale,scale_trials=scale_trials,weights=WEIGHTS,
              objective="max nDCG@3, then MRR, then min alpha+beta",selected=selected,trials=trials)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"dev_search.json").write_text(json.dumps(info,indent=2)+"\n")
if __name__=="__main__":
    main()
