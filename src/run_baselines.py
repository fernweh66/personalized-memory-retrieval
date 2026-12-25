"""Recompute three matched retrieval runs, preserving the earlier BM25 outputs."""
from collections import defaultdict, Counter
import json
import numpy as np
from . import bm25, dense
from .dataset import load_rows, retrieval_input, REPORTS
from .evaluation import evaluate, aggregate, KEYS
from .relevance import build
from .run_bm25 import SCENES

OUT=REPORTS/"phase3"
OLD=REPORTS/"phase2"
METHODS=("BM25","Dense","Recency")

def summarize(records):
    g={"overall":aggregate(records)}
    for scene in SCENES:
        g[scene]=aggregate([r for r in records if r["scene"]==scene])
    changing=[r for r in records if r["scene"]=="changing" and len(r["gold"])==2]
    g["changing_top1"]=dict(Counter(r["reasons"][0] for r in changing))
    g["changing_top3_old"]=sum("different_preference" in r["reasons"][:3] for r in changing)
    g["regular_only"]=aggregate([r for r in records if len(r["gold"])==2])
    g["ties_at_1_3"]=[sum(r["scores"][k]==r["scores"][k-1] for r in records) for k in [1,3]]
    return g

def paired(rows,ref,alt):
    # Resampling paired users preserves all of their repeated scenarios.
    user_groups=defaultdict(list)
    for a,b in zip(ref,alt,strict=True):
        if a["row"]!=b["row"]:
            raise ValueError("unpaired queries")
        user_groups[rows[a["row"]]["persona_id"]].append([b[k]-a[k] for k in KEYS])
    mat=np.array([np.mean(g,axis=0) for g in user_groups.values()])
    rng=np.random.default_rng(20261225)
    draws=rng.integers(len(mat),size=(10000,len(mat)))
    stats={}
    for col,key in enumerate(KEYS):
        low,high=np.quantile(mat[:,col][draws].mean(axis=1),[.025,.975])
        stats[key]=dict(delta=float(mat[:,col].mean()),ci95=[float(low),float(high)])
    stats["top1_transition"]=dict(Counter(str(a["hit1"])+"->"+str(b["hit1"])
                                           for a,b in zip(ref,alt)))
    return stats

def main():
    rows=load_rows()
    splits,gold,reasons,_=build(rows,OUT)
    if (OUT/"qrels.txt").read_bytes()!=(OLD/"qrels.txt").read_bytes():
        raise ValueError("Phase 2 label mismatch")
    samples=list(map(retrieval_input,rows))
    emb,metadata=dense.vectors(samples)
    records={key:{} for key in METHODS}
    for i,x in enumerate(samples):
        q,mem=x["query"],x["memories"]
        runs={"BM25":bm25.rank(q,mem),"Dense":dense.rank(q,mem,emb),"Recency":dense.recency(mem)}
        for key,result in runs.items():
            order=[pos for pos,_ in result]
            scores=[v for _,v in result]
            if sorted(order)!=list(range(1,9)) or not np.all(np.isfinite(scores)):
                raise ValueError((key,i))
            records[key][i]=dict(row=i,scene=rows[i]["instance_type"],order=order,scores=scores,
                gold=sorted(gold[i]),reasons=[reasons[i][pos] for pos in order],
                **evaluate(order,gold[i]))
    report={"model":metadata,"splits":{}}
    for group,ids in splits.items():
        reference=[json.loads(s) for s in (OLD/f"{group}.jsonl").read_text().splitlines()]
        if len(reference)!=len(ids) or any(i!=r["row"] or records["BM25"][i]["order"]!=r["order"]
                or any(records["BM25"][i][k]!=r[k] for k in KEYS) for i,r in zip(ids,reference)):
            raise ValueError("BM25 differs from Phase 2")
        subset={key:[records[key][i] for i in ids] for key in METHODS}
        report["splits"][group]={k:summarize(v) for k,v in subset.items()}
        with (OUT/f"{group}.jsonl").open("w") as out:
            for i in ids:
                print(json.dumps({k:records[k][i] for k in METHODS}),file=out)
        if group=="holdout":
            report["paired_vs_bm25"]={k:paired(rows,reference,subset[k]) for k in METHODS[1:]}
            for key in METHODS:
                print(key,report["splits"][group][key]["overall"])
    for key in METHODS:
        with (OUT/f"{key.lower()}_run.txt").open("w") as out:
            for i,record in records[key].items():
                for n,(j,score) in enumerate(zip(record["order"],record["scores"]),1):
                    print(f"{i} Q0 {i}-{j} {n} {score:.17g} {key}",file=out)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
