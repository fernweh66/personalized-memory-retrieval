import json
import math
import unittest
from statistics import mean
from src import rerank as rr, dense
from src.dataset import load_rows, make_splits, retrieval_input
from src.run_rerank import ALL, OUT, OLD, RUN_FILES, fingerprint
from src.run_baselines import SCENES

def history(text):
    return {"messages":[{"role":"user","content":text},
                        {"role":"assistant","content":"rare shared phrase"}]}

class RerankFeatures(unittest.TestCase):
    def test_time_comparison_requires_shared_evidence(self):
        hs=[history(s) for s in ("Atlas funding memo","Atlas funding plans","Falcon trails")]
        c,b=rr.context("Atlas funding",hs,12)
        self.assertGreater(c[0],0)
        self.assertLess(b[0],0)
        self.assertAlmostEqual(b[1],-b[0])
        self.assertEqual(b[2],0)
        self.assertEqual(rr.context("rare shared phrase",hs,12),([0]*3,[0]*3))
        self.assertEqual(rr.context("unseen",hs,12),([0]*3,[0]*3))

    def test_context_and_time_are_separable(self):
        items=[rr.Features(1,.7,.8,.1,-.5),rr.Features(2,.6,.2,1.,.5)]
        self.assertEqual(rr.rank(items,rr.TIME,0,.5)[0][0],2)
        self.assertEqual(rr.rank(items,rr.CONTEXT,.5,0)[0][0],1)
        self.assertEqual(rr.rank(items,rr.OURS,.5,0),rr.rank(items,rr.CONTEXT,.5,0))
        self.assertEqual(rr.rank(items,rr.OURS,.5,.5)[0][0],2)

@unittest.skipUnless((OUT/"metrics.json").exists(),"Generate phase 4 results first")
class RerankOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=load_rows()
        cls.groups=make_splits(cls.rows)
        cls.cfg=json.loads((OUT/"dev_search.json").read_text())
        cls.stats=json.loads((OUT/"metrics.json").read_text())

    def test_selection_and_no_holdout_overlap(self):
        self.assertEqual(self.cfg["rows"],self.groups["dev"])
        self.assertTrue(set(self.cfg["rows"]).isdisjoint(self.groups["holdout"]))
        self.assertEqual(self.cfg["rerank_sha256"],fingerprint())
        for m,entries in self.cfg["trials"].items():
            best=max(entries,key=lambda x:(x["ndcg3"],x["mrr"],-x["alpha"]-x["beta"]))
            self.assertEqual(self.stats["selected"][m],{k:best[k] for k in ("alpha","beta")})
            self.assertAlmostEqual(best["ndcg3"],self.stats["splits"]["dev"][m]["overall"]["ndcg3"])

    def test_all_rankings_and_independent_metrics(self):
        self.assertEqual((OUT/"qrels.txt").read_bytes(),(OLD/"qrels.txt").read_bytes())
        truth={}
        for line in (OUT/"qrels.txt").read_text().splitlines():
            q,_,doc,rel=line.split()
            truth[int(q),int(doc.split('-')[1])]=int(rel)
        for split,ids in self.groups.items():
            saved=[json.loads(s) for s in (OUT/f"{split}.jsonl").read_text().splitlines()]
            for m in ALL:
                self.assertEqual([r[m]["row"] for r in saved],ids)
                records=[]
                for i,r in zip(ids,saved):
                    order=r[m]["order"]
                    self.assertEqual(sorted(order),list(range(1,9)))
                    v=[truth[i,j] for j in order]
                    def dcg(a):
                        return a[0]+a[1]/math.log2(3)+a[2]/2
                    records.append(dict(mrr=1/(1+v.index(1)),hit1=v[0],hit3=max(v[:3]),
                            recall3=sum(v[:3])/sum(v),ndcg3=dcg(v)/dcg(sorted(v,reverse=True))))
                for group in ("overall",*SCENES):
                    selected=[r for r,i in zip(records,ids)
                              if group=="overall" or self.rows[i]["instance_type"]==group]
                    for k in selected[0]:
                        self.assertAlmostEqual(self.stats["splits"][split][m][group][k],
                                               mean(r[k] for r in selected),12)
        for name in RUN_FILES.values():
            self.assertEqual(len((OUT/f"{name}_run.txt").read_text().splitlines()),6048)

    def test_invariance_to_gold_and_input_list_order(self):
        samples=list(map(retrieval_input,self.rows))
        vec,_=dense.vectors(samples)
        for i in self.groups['pilot']:
            r=self.rows[i]
            changed={**r,"instance_type":"unknown","current_context_factor":"unused",
                     "current_contextual_preference":"unused","current_checklist":[],
                     "prior_interactions":[{"dialogue":h["dialogue"]} for h in r["prior_interactions"]]}
            other=retrieval_input(changed)
            self.assertEqual(rr.features(samples[i]["query"],samples[i]["memories"],vec,self.cfg["scale"]),
                    rr.features(other["query"],other["memories"][::-1],vec,self.cfg["scale"]))
