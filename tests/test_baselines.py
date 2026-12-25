import json
import math
import unittest
from statistics import mean
import numpy as np
from src import dense
from src.dataset import load_rows, make_splits, retrieval_input
from src.run_baselines import OUT, OLD, METHODS, SCENES

class BaselineComparison(unittest.TestCase):
    def test_dense_uses_user_text_without_position_bias(self):
        mem=[{"position":p,"messages":[{"role":"user","content":t},
              {"role":"assistant","content":"ignored"}]} for p,t in [(2,"x"),(8,"y")]]
        vec={"x":np.array([1.,0.]),"y":np.array([0.,1.])}
        self.assertEqual(dense.rank("x",mem,vec),[(2,1.),(8,0.)])
        self.assertEqual(dense.recency(mem[::-1]),[(8,8.),(2,2.)])

    @unittest.skipUnless((OUT/"metrics.json").exists(),"Generate phase 3 outputs first")
    def test_saved_rankings_and_metrics(self):
        summary=json.loads((OUT/"metrics.json").read_text())
        rows=load_rows()
        self.assertEqual((OUT/"qrels.txt").read_bytes(),(OLD/"qrels.txt").read_bytes())
        for name,ids in make_splits(rows).items():
            data=list(map(json.loads,(OUT/f"{name}.jsonl").read_text().splitlines()))
            self.assertEqual([r["Dense"]["row"] for r in data],ids)
            for m in METHODS:
                values=[]
                for i,d in zip(ids,data):
                    r=d[m]
                    self.assertEqual(r["gold"],d["BM25"]["gold"])
                    self.assertEqual(sorted(r["order"]),list(range(1,9)))
                    self.assertEqual(r["scores"],sorted(r["scores"],reverse=True))
                    if m=="Recency":
                        self.assertEqual(r["order"],list(range(8,0,-1)))
                    if m=="Dense":
                        self.assertTrue(all(-1.00001<=x<=1.00001 for x in r["scores"]))
                    v=[int(j in r["gold"]) for j in r["order"]]
                    def dcg(z):
                        return z[0]+z[1]/math.log2(3)+z[2]/2
                    values.append(dict(mrr=1/(v.index(1)+1),hit1=v[0],hit3=max(v[:3]),
                                       recall3=sum(v[:3])/sum(v),ndcg3=dcg(v)/dcg(sorted(v,reverse=True))))
                for group in ("overall",*SCENES):
                    subset=[v for i,v in zip(ids,values) if group=="overall" or rows[i]["instance_type"]==group]
                    for k in values[0]:
                        self.assertAlmostEqual(mean(v[k] for v in subset),
                            summary["splits"][name][m][group][k],12)

    @unittest.skipUnless((OUT/"metrics.json").exists() and dense.CACHE.is_dir(),"Requires cached vectors")
    def test_cached_cosines_and_positions(self):
        samples=list(map(retrieval_input,load_rows()))
        vec,meta=dense.vectors(samples)
        self.assertEqual(meta,json.loads((OUT/"metrics.json").read_text())["model"])
        for line in (OUT/"holdout.jsonl").read_text().splitlines():
            r=json.loads(line)["Dense"]
            s=samples[r["row"]]
            q=vec[s["query"]].astype(float)
            x=np.stack([vec[dense.user_text(h)] for h in s["memories"]]).astype(float)
            cos=(x@q)/(np.linalg.norm(x,axis=1)*np.linalg.norm(q))
            np.testing.assert_allclose(cos[np.array(r["order"])-1],r["scores"],atol=1e-6)

if __name__=="__main__":
    unittest.main()
