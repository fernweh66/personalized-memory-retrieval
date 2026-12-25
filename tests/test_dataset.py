import json
import unittest
from collections import Counter
from src.dataset import load_rows, make_splits, retrieval_input, DERIVED
from src.inspect_data import matching, blanks

class CupidTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_rows()
        cls.parts = make_splits(cls.rows)

    def test_snapshot(self):
        self.assertEqual(len(self.rows), 756)
        self.assertEqual(len(set(r['persona_id'] for r in self.rows)), 252)
        self.assertEqual(blanks(self.rows), 0)
        self.assertTrue(all(len(r['prior_interactions']) == 8 for r in self.rows))

    def test_user_and_query_isolation(self):
        p = self.parts
        self.assertTrue(set(p["pilot"]) <= set(p["dev"]))
        self.assertEqual(sorted(p["dev"] + p["holdout"]), list(range(756)))
        for key in ("persona_id", "current_request"):
            values = lambda name: {self.rows[i][key] for i in p[name]}
            self.assertTrue(values("dev").isdisjoint(values("holdout")))
        for name, n in (("pilot",10),("dev",50),("holdout",202)):
            groups = Counter(self.rows[i]["instance_type"] for i in p[name])
            self.assertEqual(groups, {"changing":n, "consistent":n, "contrastive":n})

    def test_no_gold_fields(self):
        with (DERIVED / "pilot.jsonl").open() as stream:
            samples = [json.loads(line) for line in stream]
        self.assertEqual([s['row_index'] for s in samples],self.parts['pilot'])
        for sample in samples:
            i = sample.pop("row_index")
            self.assertEqual(sample, retrieval_input(self.rows[i]))
            self.assertEqual(set(sample), {"query", "memories"})
            for pos,m in enumerate(sample['memories'], 1):
                self.assertEqual(set(m), {"position","messages"})
                self.assertEqual(m["position"],pos)
                self.assertTrue(all(set(msg)=={"role","content"} for msg in m['messages']))

    def test_annotation_diagnostic(self):
        self.assertEqual(Counter(len(matching(r)[1]) for r in self.rows), {2:755,4:1})
        self.assertEqual(matching(self.rows[15])[1], [1,3,5,7])

if __name__ == '__main__':
    unittest.main()
