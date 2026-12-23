from collections import Counter
from pathlib import Path
import json
import tempfile
import unittest
from psc_select import *
from run_select import parse, metrics, run, policy_values
from gemini_adapter import GeminiError

class SyntheticClient:
    def __init__(self):
        self.lookup={t["prompt"]:t["gold"] for t in read_tasks()[0]}
        self.calls=0
        self.fail=False
        self.truncate=False
        self.model_version="TEST_ONLY"
    def require_model(self,name):
        return {"name":name,"sdk_version":"TEST_ONLY"}
    def generate(self,model,prompt,settings,seed):
        self.calls+=1
        if self.fail: raise GeminiError("TEST_ONLY failure")
        return {"done_reason":"length" if self.truncate else "stop",
                "response_text":json.dumps(self.lookup[prompt]),
                "metadata":{"model_version":self.model_version,
                            "usage":{"thoughts_token_count":5,"prompt_token_count":4,"total_token_count":10}}}

class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks,cls.man=read_tasks()
    def test_frozen_and_matched(self):
        self.assertEqual(build(),self.tasks)
        self.assertEqual(len(self.tasks),288)
        self.assertEqual(len({t["family_id"] for t in self.tasks}),18)
        for rows in grouped(self.tasks).values():
            self.assertEqual(len(rows),4)
            self.assertEqual(len({canonical(t["oracle"]) for t in rows}),1)
            c=rows[0]["initial_residual_count"]
            self.assertEqual(Counter(t["record_type"] for t in rows),Counter({"scar":c,"consistent":4-c}))
            for t in rows:
                self.assertEqual(len(t["memory"]["known"]),6) # tree 4 + independent + one extra
                self.assertEqual(t["memory"]["count"],c)
                self.assertIn(t["record_edge"],t["memory"]["known"])
                self.assertEqual(t["prompt"].count("old relation: not recorded"),3)
                self.assertNotIn("scar",t["prompt"].lower())
                self.assertNotIn("random",t["prompt"].lower())
                for k,v in t["gold"].items():
                    self.assertIn(v,(t["oracle"][k],"UNKNOWN"))
                self.assertIn(t["gold"]["independent"],("0","1"))
    def test_schedule_balanced(self):
        order=schedule(self.tasks)
        self.assertEqual(len({t["id"] for t in order}),288)
        for start in range(0,288,12):
            block=order[start:start+12]
            self.assertEqual(Counter(t["initial_residual_count"] for t in block),Counter({c:4 for c in (1,2,3)}))
            self.assertEqual(len({t["case_id"] for t in block}),3)
            self.assertEqual(len({t["update_type"] for t in block}),3)
        for start in range(0,288,48):
            block=order[start:start+48]
            self.assertEqual(Counter((t["initial_residual_count"],t["update_type"]) for t in block),
                             Counter({(c,u):4 for c in (1,2,3) for u in UPDATES}))
    def test_information_reversal(self):
        for c in (1,2,3):
            rows=[t for t in self.tasks if t["initial_residual_count"]==c]
            m=metrics(rows,{})["information_only"]
            w=m["possible_worlds"]["policy_mean"]
            self.assertEqual(w["scar"],{1:1,2:3,3:3}[c])
            self.assertEqual(w["consistent"],{1:3,2:3,3:1}[c])
            x=m["all_fields_determinate"]["policy_mean"]
            if c==1:
                self.assertEqual(x["scar"],1)
                self.assertGreater(x["scar"],x["random"])
            if c==3:
                self.assertEqual(x["consistent"],1)
                self.assertLess(x["scar"],x["random"])
    def test_random_policy_weighting(self):
        for rows in grouped(self.tasks).values():
            c=rows[0]["initial_residual_count"]
            g={rows[0]["case_id"]:rows}
            m=policy_values(g,lambda t:int(t["record_type"]=="scar"))["policy_mean"]
            self.assertEqual(m,{"random":c/4,"scar":1,"consistent":0})
    def test_parse(self):
        g=self.tasks[0]["gold"]
        self.assertEqual(parse(json.dumps(g)),g)
        self.assertEqual(parse("```json\n"+json.dumps(g)+"\n```"),g)
        self.assertIsNone(parse('{"prior":"SAT",'+json.dumps(g)[1:]))
        self.assertIsNone(parse(json.dumps({**g,"independent":1})))
    def test_resume_and_report(self):
        c=SyntheticClient()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            r=run(out,client=c,max_new=12,progress=False)
            self.assertEqual(r["completed"],12)
            self.assertEqual(r["selection"]["completed_cases"],3)
            r=run(out,client=c,max_new=0,progress=False)
            self.assertTrue(r["complete_valid"])
            self.assertEqual(c.calls,288)
            self.assertEqual(r["api_usage"]["reported_token_totals"]["total_token_count"],2880)
            for d in [r["selection"],*r["by_initial_residual_count"].values(),*r["by_update"].values()]:
                a=d["all_attempted_cases"]
                for p in POLICIES:
                    self.assertAlmostEqual(a["oracle_exact"]["policy_mean"][p],d["information_only"]["all_fields_determinate"]["policy_mean"][p])
                    self.assertEqual(a["evidence_exact"]["policy_mean"][p],1)
                    self.assertEqual(a["valid_response"]["policy_mean"][p],1)
                    self.assertEqual(a["thoughts_tokens"]["policy_mean"][p],5)
            self.assertIsNotNone(r["selection"]["all_attempted_cases"]["oracle_exact"]["contrasts"]["scar_minus_random"]["cluster_bootstrap95"])
            self.assertEqual(run(out,report_only=True),r)
            run(out,max_new=0,client=c,progress=False)
            self.assertEqual(c.calls,288)
            with self.assertRaises(ValueError): run(out,budget=4096,client=c,progress=False)
    def test_fail_and_truncation(self):
        c=SyntheticClient()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            c.fail=True
            r=run(out,client=c,max_new=4,progress=False)
            self.assertEqual(r["completed"],0)
            self.assertIn("last_error",r)
            c.fail=False;c.truncate=True
            r=run(out,client=c,max_new=1,progress=False)
            self.assertEqual(r["completed"],1)
            self.assertEqual(r["selection"]["completed_cases"],0)
            c.truncate=False
            r=run(out,client=c,max_new=3,progress=False)
            d=r["selection"]
            self.assertEqual(d["completed_cases"],1)
            self.assertEqual(d["complete_valid_cases"],0)
            self.assertEqual(d["all_attempted_cases"]["valid_response"]["policy_mean"]["random"],0.75)
            self.assertEqual(d["all_attempted_cases"]["evidence_exact"]["policy_mean"]["random"],0.75)
            c.model_version="CHANGED"
            r=run(out,client=c,max_new=1,progress=False)
            self.assertEqual(r["completed"],4)
            self.assertIn("last_error",r)

if __name__=="__main__": unittest.main(verbosity=2)
