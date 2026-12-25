"""Audit the pinned snapshot, write reproducible splits and pilot review material."""
from collections import Counter, defaultdict
from statistics import mean
import json
from .dataset import DERIVED, REPORTS, SEED, load_rows, make_splits, retrieval_input
from .download import REV, SHA256

def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def matching(r):
    # Annotation equality is only a diagnostic, not a human relevance judgment.
    same = [j for j,h in enumerate(r["prior_interactions"], 1)
            if h["context_factor"] == r["current_context_factor"]]
    exact = [j for j in same if r["prior_interactions"][j-1]["contextual_preference"]
             == r["current_contextual_preference"]]
    return same, exact

def blanks(value):
    if isinstance(value, (dict, list)):
        vals = value.values() if isinstance(value, dict) else value
        return sum(blanks(x) for x in vals) if value else 1
    return int(value is None or not str(value).strip())

def main():
    rows = load_rows()
    splits = make_splits(rows)
    DERIVED.mkdir(exist_ok=True, parents=True)
    REPORTS.mkdir(exist_ok=True, parents=True)
    save(DERIVED / "splits.json", dict(seed=SEED, revision=REV, **splits))
    by_type, by_user = defaultdict(list), defaultdict(list)
    for i,r in enumerate(rows):
        by_type[r['instance_type']].append(i)
        by_user[r['persona_id']].append(i)
    histories = [h for r in rows for h in r["prior_interactions"]]
    dialogs = [h["dialogue"] for h in histories]
    lengths = [len(d) for d in dialogs]
    stats = dict(revision=REV, sha256=SHA256, samples=len(rows), users=len(by_user),
                 unique_queries=len({r['current_request'] for r in rows}),
                 same_query_per_user=sum(len({rows[i]["current_request"] for i in ids})==1
                                         for ids in by_user.values()),
                 history_sizes=Counter(len(r['prior_interactions']) for r in rows),
                 histories=len(histories), distinct_dialogues=len({tuple((m['role'],m['content'])
                 for m in d) for d in dialogs}), roles=Counter(m['role'] for d in dialogs for m in d),
                 messages=sum(lengths), messages_per_history=[min(lengths),mean(lengths),max(lengths)],
                 nonalternating=sum(any(m["role"]!=("user","assistant")[j%2]
                                      for j,m in enumerate(d)) for d in dialogs),
                 empty_fields=blanks(rows), checklist_sizes=Counter(len(r['current_checklist']) for r in rows),
                 groups={}, splits={}, review=[])
    for k,ids in splits.items():
        stats['splits'][k] = dict(users=len({rows[i]['persona_id'] for i in ids}), n=len(ids),
                                 types=Counter(rows[i]['instance_type'] for i in ids))
    for k,ids in sorted(by_type.items()):
        matches = [matching(rows[i]) for i in ids]
        stats['groups'][k] = dict(n=len(ids), same_context=Counter(len(s) for s,e in matches),
            exact_match_count=Counter(len(e) for s,e in matches),
            exact_match_position=Counter(j for s,e in matches for j in e),
            latest_three_hit=sum(any(j>=6 for j in e) for s,e in matches))
        for i,(s,e) in zip(ids,matches):
            if len(e)!=2 or (k=='changing' and e!=s[-2:]):
                stats['review'].append(dict(row_index=i, persona_id=rows[i]['persona_id'],
                         scene=k, same_context=s, exact_match=e))
    save(REPORTS / "summary.json", stats)
    with (DERIVED / "pilot.jsonl").open("w", encoding="utf-8") as f:
        for i in splits['pilot']:
            f.write(json.dumps({"row_index":i, **retrieval_input(rows[i])},ensure_ascii=False)+"\n")
    review = ["# CUPID 开发样本核对表", "",
        "仅供人工核对。行号从 0 开始，会话位置从 1 开始，越靠后越新。星号表示上下文和偏好标注均完全相同，尚未人工确认相关性。",""]
    def clean(s):
        return ' '.join(s.split()).replace('|','／')
    for i in splits['pilot']:
        r=rows[i]
        same,exact=matching(r)
        review += [f"## 第 {i} 行 · {r['instance_type']} · {r['persona_id']}", "",
            "**请求节选**  "+clean(r["current_request"])[:280], "",
            "**目标场景**  "+clean(r["current_context_factor"]), "",
            "**当前偏好**  "+clean(r["current_contextual_preference"]), "",
            "| 位置 | 场景 | 历史偏好 |","|---:|---|---|"]
        for j,h in enumerate(r["prior_interactions"],1):
            mark = " ★" if j in exact else ""
            review.append(f"| {j}{mark} | {clean(h['context_factor'])} | {clean(h['contextual_preference'])} |")
        review.append("")
    (REPORTS / "pilot_review.md").write_text("\n".join(review), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
