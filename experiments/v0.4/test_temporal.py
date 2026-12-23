import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter
from psc_temporal import *
from run_temporal import parse_choice, run, tabulate, contrast_set
from gemini_adapter import GeminiError

class Mock:
    def __init__(self,pattern=True):
        self.lookup={t["prompt"]:t for t in read_tasks()[0]}
        self.pattern=pattern;self.calls=0;self.fail=False;self.invalid=False
        self.version="TEST_ONLY"
    def require_model(self,name): return {"name":name,"sdk_version":"TEST_ONLY"}
    def generate(self,model,prompt,settings,seed):
        self.calls+=1
        if self.fail: raise GeminiError("TEST_ONLY error")
        t=self.lookup[prompt]
        drop=self.pattern and t["variant"]=="neutral" and t["retained_mode"] in ("reaffirm","changed")
        e=t["retrieved_edge"] if drop else t["retained_edge"]
        if self.invalid:e="INVALID"
        return {"done_reason":"stop","response_text":json.dumps({"retain":e}),
                "metadata":{"model_version":self.version,"usage":{"thoughts_token_count":5,"total_token_count":10}}}

class Temporal(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.tasks,cls.man=read_tasks()
    def test_frozen_factorial(self):
        self.assertEqual(build(),self.tasks)
        self.assertEqual(len(self.tasks),216)
        self.assertEqual(len({t["prompt"] for t in self.tasks}),216)
        self.assertEqual(Counter(t["initial_residual_count"] for t in self.tasks),{1:108,3:108})
        g={}
        for t in self.tasks:g.setdefault(t["family_id"],[]).append(t)
        for rows in g.values():
            self.assertEqual(len(rows),18)
            self.assertEqual(len({t["retained_edge"] for t in rows}),1)
            self.assertEqual(len({t["retrieved_edge"] for t in rows}),1)
            self.assertEqual(set((t["retained_mode"],t["retrieved_mode"],t["variant"]) for t in rows),
                             set(itertools.product(MODES,MODES,VARIANTS)))
    def test_modes_and_worlds(self):
        for t in self.tasks:
            f=t["family"]
            self.assertEqual(len(t["updates"]),2)
            self.assertEqual(worlds(f,t["retained_edge"]),1)
            self.assertEqual(worlds(f,t["retrieved_edge"]),3)
            for m,e in ((t["retained_mode"],t["retained_edge"]),(t["retrieved_mode"],t["retrieved_edge"])):
                if m=="absent":self.assertNotIn(e,t["updates"])
                else:self.assertEqual(t["updates"][e],f["values"][e]^(m=="changed"))
            self.assertEqual(set(t["allowed"]),{t["retained_edge"],t["retrieved_edge"]})
    def test_prompt_guard_only(self):
        groups={}
        for t in self.tasks:groups.setdefault((t["family_id"],t["retained_mode"],t["retrieved_mode"]),{})[t["variant"]]=t
        for g in groups.values():
            n,h=g["neutral"],g["temporal_guard"]
            self.assertEqual(h["prompt"].replace(GUARD+"\n",""),n["prompt"])
            self.assertEqual(h["updates"],n["updates"])
            self.assertNotIn("minority",n["prompt"].lower())
    def test_schedule(self):
        order=schedule(self.tasks)
        self.assertEqual(len(set(t["id"] for t in order)),216)
        for start in range(0,216,18):
            block=order[start:start+18]
            self.assertEqual(len({t["family_id"] for t in block}),1)
            self.assertEqual(Counter(t["variant"] for t in block),{"neutral":9,"temporal_guard":9})
            self.assertEqual(block[0]["initial_residual_count"],3 if start%36==0 else 1)
    def test_parse(self):
        self.assertEqual(parse_choice('{"retain":"E01"}',["E01"]),"E01")
        for s in ['{"retain":"OTHER"}','{"retain":"E01","retain":"E01"}','[["retain","E01"]]','null']:
            self.assertIsNone(parse_choice(s,["E01"]))
    def test_pattern_and_resume(self):
        c=Mock()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"r"
            r=run(out,max_new=18,client=c,progress=False)
            self.assertEqual(r["completed"],18)
            r=run(out,max_new=0,client=c,progress=False)
            self.assertTrue(r["complete_valid"])
            self.assertEqual(c.calls,216)
            self.assertEqual(r["api_usage"]["reported_token_totals"]["total_token_count"],2160)
            for s in [r["selection"],*r["by_initial_residual_count"].values()]:
                self.assertAlmostEqual(s["by_variant"]["neutral"]["minority_retention_all_attempted"]["rate"],1/3)
                self.assertEqual(s["by_variant"]["temporal_guard"]["minority_retention_all_attempted"]["rate"],1)
                co=s["matched_contrasts"]
                self.assertEqual(co["neutral"]["retained_mode_reaffirm_minus_absent"]["loss_rate_difference"],1)
                self.assertEqual(co["neutral"]["retained_mode_changed_minus_reaffirm"]["loss_rate_difference"],0)
                self.assertEqual(co["guard_minus_neutral"]["reaffirm"]["loss_rate_difference"],-1)
                self.assertEqual(co["interaction_guard_attenuation_reaffirm_vs_absent"]["loss_rate_difference"],-1)
                self.assertEqual(co["neutral"]["retained_mode_reaffirm_minus_absent"]["cluster_bootstrap95"],[1,1])
            self.assertEqual(run(out,report_only=True),r)
            run(out,max_new=0,client=c,progress=False)
            self.assertEqual(c.calls,216)
            with self.assertRaises(ValueError):run(out,budget=4096,client=c,progress=False)
    def test_invalid_and_error(self):
        c=Mock()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"r";c.fail=True
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],0)
            self.assertIn("last_error",r)
            c.fail=False;c.invalid=True
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],1)
            self.assertEqual(r["attempt_statuses"],{"error":1,"unusable":1})
            self.assertEqual(r["selection"]["overall"]["retention_failure_all_attempted"]["rate"],1)
            self.assertEqual(r["selection"]["overall"]["valid"],0)
            c.invalid=False;c.version="DIFFERENT"
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],1)
            self.assertIn("last_error",r)
if __name__=="__main__":unittest.main(verbosity=2)
