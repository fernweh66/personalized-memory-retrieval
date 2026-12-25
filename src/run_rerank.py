"""Apply locked dev settings. Reuse and verify the three Phase 3 baselines."""
import json
from dataclasses import asdict
import math
from . import dense, rerank as rr
from .dataset import load_rows, retrieval_input, make_splits
from .evaluation import evaluate, KEYS
from .run_baselines import summarize, paired, METHODS, OUT as OLD
from .relevance import build
from .tune_rerank import OUT, fingerprint

ALL=(*METHODS,*rr.VARIANTS)
RUN_FILES={rr.TIME:"dense_time",rr.CONTEXT:"dense_context",rr.OURS:"ours",rr.ADDITIVE:"additive"}
def record(i,scene,run,truth,why):
    order=[j for j,_ in run]
    scores=[v for _,v in run]
    if (sorted(order)!=list(range(1,9)) or not all(map(math.isfinite,scores))
            or scores!=sorted(scores,reverse=True)):
        raise ValueError(f"Invalid ranking for row {i}")
    return dict(row=i,scene=scene,order=order,scores=scores,gold=sorted(truth),
                reasons=[why[j] for j in order],**evaluate(order,truth))

def diagnostics(records):
    summary=summarize(records)
    changing=[r for r in records if r["scene"]=="changing" and len(r["gold"])==2]
    summary["conflict_n"]=len(changing)
    summary["old_first_rate"]=summary["changing_top1"].get("different_preference",0)/len(changing)
    summary["both_current_top2"]=sum(set(r["order"][:2])==set(r["gold"]) for r in changing)
    summary["old_in_top2"]=sum("different_preference" in r["reasons"][:2] for r in changing)
    summary["mixed_top3"]=sum(r["hit3"] and "different_preference" in r["reasons"][:3]
                              for r in changing)
    return summary

def main():
    rows=load_rows()
    cfg=json.loads((OUT/"dev_search.json").read_text())
    if cfg["rows"]!=make_splits(rows)["dev"] or cfg["rerank_sha256"]!=fingerprint():
        raise ValueError("Re-run python -m src.tune_rerank before evaluating")
    splits,gold,why,_=build(rows,OUT)
    if (OUT/"qrels.txt").read_bytes()!=(OLD/"qrels.txt").read_bytes():
        raise ValueError("Phase 3 label mismatch")
    samples=list(map(retrieval_input,rows))
    emb,meta=dense.vectors(samples)
    if meta!=cfg["model"] or meta!=json.loads((OLD/"metrics.json").read_text())["model"]:
        raise ValueError("Dense embedding cache changed")
    data={}
    for part in ("dev","holdout"):
        for bundle in map(json.loads,(OLD/f"{part}.jsonl").read_text().splitlines()):
            i=bundle["Dense"]["row"]
            if i not in splits[part] or i in data:
                raise ValueError("Wrong split")
            group=rows[i]["instance_type"]
            for method in METHODS:
                ref=bundle[method]
                checked=record(i,group,list(zip(ref["order"],ref["scores"],strict=True)),gold[i],why[i])
                if checked!=ref:
                    raise ValueError("Phase 3 metric or label drift")
            x=samples[i]
            fs=rr.features(x["query"],x["memories"],emb,cfg["scale"])
            if [f.position for f in fs]!=bundle["Dense"]["order"]:
                raise ValueError("Dense ranking changed")
            for method in rr.VARIANTS:
                ranking=rr.rank(fs,method,**cfg["selected"][method])
                bundle[method]=record(i,group,ranking,gold[i],why[i])
            bundle["features"]=[asdict(f) for f in sorted(fs,key=lambda f:f.position)]
            data[i]=bundle
    if len(data)!=len(rows):
        raise ValueError("Incomplete baseline results")
    summary={"selected":cfg["selected"],"scale":cfg["scale"],"decay":cfg["decay"],"splits":{}}
    for name,ids in splits.items():
        items={m:[data[i][m] for i in ids] for m in ALL}
        summary["splits"][name]={m:diagnostics(r) for m,r in items.items()}
        with (OUT/f"{name}.jsonl").open("w") as out:
            for i in ids:
                print(json.dumps(data[i]),file=out)
        if name=="holdout":
            summary["ours_minus_reference"]={m:paired(rows,items[m],items[rr.OURS])
                                        for m in ("Dense",rr.CONTEXT,rr.ADDITIVE)}
            for m,s in summary["splits"][name].items():
                print(m,s["overall"],s["changing_top1"])
    for method,slug in RUN_FILES.items():
        with (OUT/f"{slug}_run.txt").open("w") as out:
            for i in sorted(data):
                r=data[i][method]
                for k,(j,score) in enumerate(zip(r["order"],r["scores"]),1):
                    print(f"{i} Q0 {i}-{j} {k} {score:.17g} {slug}",file=out)
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")

if __name__=="__main__":
    main()
