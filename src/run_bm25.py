"""Reproduce the CUPID proxy labels, BM25 run and per-query diagnostics."""
import json
from .dataset import load_rows, retrieval_input, REPORTS
from .relevance import build
from .bm25 import rank, PARAMS
from .evaluation import evaluate, aggregate

OUT=REPORTS/"phase2"
SCENES=("consistent","contrastive","changing")

def main():
    rows=load_rows()
    splits, gold, reasons, checks=build(rows,OUT)
    records={}
    trec=[]
    for i,row in enumerate(rows):
        s=retrieval_input(row)
        results=rank(s["query"],s["memories"])
        order=[j for j,score in results]
        if set(order)!=set(range(1,9)):
            raise ValueError(i)
        for n,(j,score) in enumerate(results,1):
            trec.append(f"{i} Q0 {i}-{j} {n} {score:.17g} bm25-user\n")
        records[i]=dict(row=i,scene=row["instance_type"],order=order,
             scores=[score for j,score in results],gold=sorted(gold[i]),
             reasons=[reasons[i][j] for j in order],
             first_rank=next(n for n,j in enumerate(order,1) if j in gold[i]),
             **evaluate(order,gold[i]))
    (OUT/"run.txt").write_text("".join(trec))
    summary={"parameters":PARAMS,"splits":{}}
    for name,ids in splits.items():
        samples=[records[i] for i in ids]
        (OUT/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in samples))
        groups={"overall":aggregate(samples)}
        for scene in SCENES:
            part=[r for r in samples if r["scene"]==scene]
            groups[scene]=aggregate(part)
        groups["top3_tie_boundary"]=sum(r["scores"][2]==r["scores"][3] for r in samples)
        groups["top1_tie"]=sum(r["scores"][0]==r["scores"][1] for r in samples)
        varied=[r for r in samples if r["scene"]=="changing" and len(r["gold"])==2]
        groups["changing_regular"]=aggregate(varied)
        groups["changing_old_top1"]=sum(r["reasons"][0]=="different_preference" for r in varied)
        groups["changing_old_only_top3"]=sum(not r["hit3"] and "different_preference" in r["reasons"][:3] for r in varied)
        groups["regular_only"]=aggregate([r for r in samples if len(r["gold"])==2])
        summary["splits"][name]=groups
        print(name,groups["overall"])
    (OUT/"bm25_metrics.json").write_text(json.dumps(summary,indent=2)+"\n")

if __name__=="__main__":
    main()
