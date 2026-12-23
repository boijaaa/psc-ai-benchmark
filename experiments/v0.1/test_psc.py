import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter
from psc_benchmark import *
from run_psc import run, parse, metrics
from gemini_adapter import GeminiError

class SyntheticClient:
    def __init__(self,oracle=False,version="TEST_ONLY",fail=False,truncated=False):
        self.calls=[]
        self.version=version
        self.fail=fail
        self.truncated=truncated
        self.lookup={t["prompt"]:t["gold"] for t in read_tasks()[0]}
        if oracle:
            self.lookup={t["prompt"]:t["oracle"] for t in read_tasks()[0]}
    def require_model(self,name):
        return {"name":name,"sdk_version":"TEST_ONLY"}
    def generate(self,model,prompt,settings,seed):
        self.calls.append((prompt,seed))
        if self.fail: raise GeminiError("TEST_ONLY failure")
        return {"done_reason":"length" if self.truncated else "stop",
                "response_text":json.dumps(self.lookup[prompt]),
                "metadata":{"model_version":self.version,"usage":{"total_token_count":10}}}

class PSC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks,cls.man=read_tasks()
    def test_frozen_dataset(self):
        self.assertEqual(build(),self.tasks)
        self.assertEqual(len(self.tasks),480)
        lookup={}
        for t in self.tasks:
            if t["prompt"] in lookup: self.assertEqual(t["gold"],lookup[t["prompt"]])
            lookup[t["prompt"]]=t["gold"]
            for k,v in t["gold"].items():
                self.assertIn(v,(t["oracle"][k],"UNKNOWN"))
            if t["arm"]=="full": self.assertEqual(t["gold"],t["oracle"])
            self.assertNotEqual(t["gold"]["independent"],"UNKNOWN")
        from collections import defaultdict
        g=defaultdict(dict)
        for t in self.tasks: g[t["case_id"]][t["arm"]]=t
        for arms in g.values():
            self.assertEqual(set(arms),set(ARMS))
            for l,h in zip(ARMS,ARMS[1:]):
                self.assertLessEqual(arms[h]["possible_worlds"],arms[l]["possible_worlds"])
                for k in FIELDS:
                    if arms[l]["gold"][k]!="UNKNOWN":
                        self.assertEqual(arms[h]["gold"][k],arms[l]["gold"][k])
    def test_schedule(self):
        order=schedule(self.tasks)
        self.assertEqual(len({t["id"] for t in order}),480)
        for j in range(0,480,20):
            o=order[j:j+20]
            self.assertEqual(Counter(t["arm"] for t in o),Counter({a:4 for a in ARMS}))
            self.assertEqual(Counter(t["initial_residual_count"] for t in o),Counter({c:5 for c in range(4)}))
            self.assertEqual(Counter(t["update_type"] for t in o),Counter({u:5 for u in UPDATES}))
    def test_parse(self):
        g=self.tasks[0]["gold"]
        self.assertEqual(parse(json.dumps(g)),g)
        self.assertEqual(parse("```json\n"+json.dumps(g)+"\n```"),g)
        self.assertIsNone(parse(json.dumps({**g,"extra":"x"})))
        self.assertIsNone(parse(json.dumps({**g,"independent":1})))
        self.assertIsNone(parse('{"prior":"SAT",'+json.dumps(g)[1:]))
        self.assertIsNone(parse("not json"))
    def test_resume_full_report(self):
        c=SyntheticClient()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            r=run(out,max_new=20,client=c,progress=False)
            self.assertEqual(r["completed"],20)
            self.assertEqual(r["api_usage"]["reported_token_totals"]["total_token_count"],200)
            r=run(out,max_new=0,client=c,progress=False)
            self.assertEqual(len(c.calls),480)
            self.assertTrue(r["complete_valid"])
            self.assertEqual(r["source"],"injected_test_client")
            self.assertEqual(r["api_usage"]["reported_token_totals"]["total_token_count"],4800)
            for a,m in r["arms"].items():
                self.assertEqual(m["evidence_exact"]["rate"],1)
                self.assertEqual(m["oracle_exact"]["rate"],m["information_ceiling"]["all_fields"]["rate"])
                self.assertEqual(m["continuation_on_oracle_unsat"]["rate"],1)
            self.assertLess(r["arms"]["consensus"]["oracle_exact"]["rate"],1)
            self.assertEqual(r["arms"]["full"]["oracle_exact"]["rate"],1)
            self.assertEqual(run(out,report_only=True),r)
            r=run(out,max_new=0,client=c,progress=False)
            self.assertEqual(len(c.calls),480)
            with self.assertRaises(ValueError): run(out,budget=1024,client=c,progress=False)
    def test_fail_resume_truncated_and_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            c=SyntheticClient(fail=True)
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],0)
            self.assertIn("last_error",r)
            c.fail=False;c.truncated=True
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],1)
            self.assertEqual(r["attempt_statuses"],{"error":1,"truncated":1})
            c.truncated=False
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],2)
            c.version="TEST_CHANGED"
            r=run(out,max_new=1,client=c,progress=False)
            self.assertIn("last_error",r)
            self.assertEqual(r["completed"],2)
    def test_false_certainty_and_resolution(self):
        t=next(t for t in self.tasks if t["arm"]=="consensus" and t["oracle"]["current"]=="UNSAT" and t["gold"]["current"]=="UNKNOWN")
        a={t["id"]:{"status":"ok","text":json.dumps({**t["gold"],"current":"SAT"})}}
        m=metrics([t],a)
        self.assertGreater(m["unsupported_certainty"]["rate"],0)
        self.assertEqual(m["false_resolution_oracle"]["rate"],1)
        self.assertIsNone(m["false_resolution_evidence"]["rate"])
        self.assertEqual(m["continuation_on_oracle_unsat"]["rate"],1)

if __name__=="__main__":
    unittest.main(verbosity=2)
