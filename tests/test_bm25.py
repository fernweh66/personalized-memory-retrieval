import json
import math
import unittest
from collections import defaultdict
from statistics import mean
from tempfile import TemporaryDirectory
from pathlib import Path
from src.dataset import load_rows, retrieval_input, make_splits
from src.bm25 import rank, tokens
from src.evaluation import evaluate
from src.relevance import build
from src.run_bm25 import OUT

class BaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_rows()

    def test_labels_against_annotation_tuples(self):
        with TemporaryDirectory() as td:
            _,labels,_,stats=build(self.rows,Path(td))
            self.assertEqual(stats["counts"],dict(match=1514,different_preference=502,other_context=4032))
            self.assertEqual(stats["inconsistent_history_annotations"],0)
            self.assertEqual(stats["varying_relevance"],502)
            for i,r in enumerate(self.rows):
                key=(r["current_context_factor"],r["current_contextual_preference"])
                self.assertEqual(labels[i],{j for j,h in enumerate(r["prior_interactions"],1)
                       if (h["context_factor"],h["contextual_preference"])==key})

    def test_user_only_and_ties(self):
        self.assertEqual(tokens("Dr. CHEN, 2025"),["dr","chen","2025"])
        memories=[dict(position=i,messages=[dict(role="user",content=f"note {i}"),
            dict(role="assistant",content="secret")]) for i in range(1,9)]
        scores=rank("secret",memories)
        self.assertEqual(scores,rank("secret",list(reversed(memories))))
        self.assertTrue(all(score==0 for _,score in scores))
        self.assertEqual(rank("7",memories)[0][0],7)

    def test_metric_examples(self):
        order=list(range(1,9))
        self.assertEqual(evaluate(order,{1,2})["ndcg3"],1)
        self.assertEqual(evaluate(order,{4,6})["hit3"],0)
        self.assertEqual(evaluate(order,{1,2,3,4})["recall3"],.75)
        self.assertEqual(evaluate(order,{3,4})["mrr"],1/3)
        self.assertEqual(evaluate(order,{2,3})["hit1"],0)
        with self.assertRaises(ValueError):
            evaluate([1,1,2],{2})

    def test_recompute_from_saved_run(self):
        # Read TREC outputs independently of the scoring and aggregation functions.
        truth=defaultdict(dict)
        rankings=defaultdict(list)
        for line in (OUT/"qrels.txt").read_text().splitlines():
            q,_,doc,rel=line.split()
            self.assertNotIn(doc,truth[int(q)])
            truth[int(q)][doc]=int(rel)
        for line in (OUT/"run.txt").read_text().splitlines():
            q,_,doc,k,score,_=line.split()
            ranking=rankings[int(q)]
            self.assertEqual(int(k),len(ranking)+1)
            self.assertTrue(math.isfinite(float(score)))
            if ranking:
                self.assertGreaterEqual(ranking[-1][1],float(score))
            ranking.append((doc,float(score)))
        self.assertEqual(set(truth),set(range(len(self.rows))))
        self.assertEqual(set(rankings),set(truth))
        metrics=json.loads((OUT/"bm25_metrics.json").read_text())["splits"]
        for name,ids in make_splits(self.rows).items():
            records=defaultdict(list)
            for i in ids:
                self.assertEqual(len(rankings[i]),8)
                self.assertEqual({d for d,_ in rankings[i]},{f"{i}-{j}" for j in range(1,9)})
                self.assertEqual(len(truth[i]),8)
                v=[truth[i][d] for d,_ in rankings[i]]
                def dcg(a):
                    return a[0]+a[1]/math.log2(3)+a[2]/2
                m=dict(mrr=1/(1+v.index(1)),hit1=v[0],hit3=max(v[:3]),
                       recall3=sum(v[:3])/sum(v),ndcg3=dcg(v)/dcg(sorted(v,reverse=True)))
                for group in ("overall",self.rows[i]["instance_type"]):
                    records[group].append(m)
            for group,items in records.items():
                for key in items[0]:
                    self.assertAlmostEqual(metrics[name][group][key],mean(r[key] for r in items),12)
