"""Create session-level proxy judgments. Never import these into the retriever."""
from collections import Counter, defaultdict
from pathlib import Path
import json
from .dataset import DERIVED, make_splits
from .download import REV, SHA256

def label(row, history):
    if history["context_factor"] != row["current_context_factor"]:
        return "other_context"
    if history["contextual_preference"] != row["current_contextual_preference"]:
        return "different_preference"
    return "match"

def build(rows, out):
    split_info=json.loads((DERIVED/"splits.json").read_text())
    splits=make_splits(rows)
    if split_info["revision"]!=REV or any(split_info[k]!=v for k,v in splits.items()):
        raise ValueError("Split mismatch. Check the data snapshot and user groups.")
    for field in ["current_request","persona_id"]:
        if {rows[i][field] for i in splits["dev"]} & {rows[i][field] for i in splits["holdout"]}:
            raise ValueError("Shared "+field)
    out.mkdir(exist_ok=True,parents=True)
    qrels, reasons = {}, {}
    reuse=defaultdict(set)
    anns=defaultdict(set)
    counts=Counter()
    lines=[]
    for i,r in enumerate(rows):
        hs=r["prior_interactions"]
        if len(hs)!=8 or not all(r.get(f) and r[f].strip() for f in
                  ("current_context_factor","current_contextual_preference","current_request")):
            raise ValueError(f"Incomplete request {i}")
        reasons[i]={}
        for j,h in enumerate(hs,1):
            if not (h["context_factor"].strip() and h["contextual_preference"].strip() and h["dialogue"]):
                raise ValueError((i,j))
            reason=label(r,h)
            reasons[i][j]=reason
            counts[reason]+=1
            rel=int(reason=="match")
            key=tuple((m["role"],m["content"]) for m in h["dialogue"])
            reuse[key].add(rel)
            anns[key].add((h["context_factor"],h["contextual_preference"]))
            lines.append(f"{i} 0 {i}-{j} {rel}\n")
        qrels[i]={j for j,v in reasons[i].items() if v=="match"}
        if not qrels[i]:
            raise ValueError(f"No positive for {i}")
    (out/"qrels.txt").write_text("".join(lines))
    stats={"revision":REV,"sha256":SHA256,"counts":dict(counts),
           "unique_dialogues":len(reuse),
           "varying_relevance":sum(len(v)>1 for v in reuse.values()),
           "inconsistent_history_annotations":sum(len(v)>1 for v in anns.values()),
           "nonstandard_positive_counts":{i:sorted(v) for i,v in qrels.items() if len(v)!=2},
           "splits":{}}
    for name,ids in splits.items():
        stats["splits"][name]={"queries":len(ids),"pairs":sum(len(reasons[i]) for i in ids),
              "positives":sum(len(qrels[i]) for i in ids),
              "groups":dict(Counter(rows[i]["instance_type"] for i in ids))}
    (out/"validation.json").write_text(json.dumps(stats,indent=2)+"\n")
    return splits,qrels,reasons,stats
