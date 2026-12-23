import json
import tempfile
import unittest
from pathlib import Path
from collections import Counter
from psc_adaptive import *
from run_adaptive import run, parse_choice, preference, distributions, family_scores, make_job
from gemini_adapter import GeminiError

class Mock:
    def __init__(self):
        self.lookup={}
        self.kinds={}
        self.calls=[]
        self.fail=False
        self.invalid_encode=False
        self.model_version="TEST_ONLY"
        for item in read_families()[0]:
            f=item["family"]
            p=item["encode_prompt"]
            self.lookup[p]={"retain":sorted(preference(item,f["chords"],"rarity"))[0]}
            self.kinds[p]="encode"
            for e in f["chords"]+[None]:
                p,allowed=revise_prompt(f,e,item["retrieve"],item["history"][0])
                self.lookup[p]={"retain":sorted(preference(item,allowed,"rarity"))[0]}
                self.kinds[p]="revise"
            for s in item["stages"]:
                for t in s["records"]:
                    self.lookup[t["prompt"]]=t["gold"]
                    self.kinds[t["prompt"]]="evaluate"
    def require_model(self,name):
        return {"name":name,"sdk_version":"TEST_ONLY"}
    def generate(self,model,prompt,settings,seed):
        self.calls.append(prompt)
        if self.fail: raise GeminiError("TEST_ONLY failed")
        data=self.lookup[prompt]
        if self.invalid_encode and self.kinds[prompt]=="encode": data={"retain":"INVALID"}
        return {"done_reason":"stop","response_text":json.dumps(data),
                "metadata":{"model_version":self.model_version,
                            "usage":{"thoughts_token_count":5,"prompt_token_count":4,"total_token_count":10}}}

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fs,cls.man=read_families()
    def test_frozen(self):
        self.assertEqual(build(),self.fs)
        self.assertEqual(len(self.fs),18)
        ids=[j for f in self.fs for j in execution_ids(f)]
        self.assertEqual(len(set(ids)),252)
        self.assertEqual(Counter(f["initial_residual_count"] for f in self.fs),{1:6,2:6,3:6})
        for f in self.fs:
            self.assertEqual(len(set(s["probe"] for s in f["stages"])),3)
            for s in f["stages"]:
                self.assertEqual(len(s["records"]),4)
                for t in s["records"]:
                    self.assertEqual(t["prompt"].count("old relation: not recorded"),3)
                    self.assertEqual(t["prompt"].count("Update "),s["stage"])
                    for k,g in t["gold"].items():
                        self.assertIn(g,(t["oracle"][k],"UNKNOWN"))
    def test_selection_no_future_and_allowed(self):
        for item in self.fs:
            f=item["family"];p=item["encode_prompt"]
            self.assertNotIn("AUTHORIZED UPDATE 1",p)
            for e in f["chords"]+[None]:
                r,allowed=revise_prompt(f,e,item["retrieve"],item["history"][0])
                self.assertEqual(set(allowed),{x for x in (e,item["retrieve"]) if x is not None})
                self.assertNotIn("Update 2:",r)
                self.assertNotIn("Update 3:",r)
                self.assertNotIn("old_relation:",r)
                self.assertNotIn("old relation: not recorded",r)
    def test_parse_choice(self):
        self.assertEqual(parse_choice('{"retain":"E01"}',["E01"]),"E01")
        self.assertEqual(parse_choice('```json\n{"retain":"E01"}\n```',["E01"]),"E01")
        for s in ['{"retain":"OTHER"}','{"retain":"E01","extra":1}','{"retain":"E01","retain":"E02"}','[["retain","E01"]]','null','"E01"']:
            self.assertIsNone(parse_choice(s,["E01","E02"]))
    def test_distributions(self):
        for item in self.fs:
            f=item["family"];edges=f["chords"];fid=item["family_id"]
            first=edges[0];after=item["retrieve"]
            d=distributions(item,{fid+"/encode":{"retained":first},fid+"/revise":{"retained":after}})
            self.assertEqual(d["model_frozen"],[{first:1}]*3)
            self.assertEqual(d["model_adaptive"],[{first:1},{after:1},{after:1}])
            for p,ss in d.items():
                for dist in ss:
                    self.assertAlmostEqual(sum(dist.values()),1)
                    self.assertTrue(set(dist).issubset(edges))
            r=d["random_adaptive"][1]
            self.assertAlmostEqual(r[after],0.625)
            for e in set(edges)-{after}:self.assertAlmostEqual(r[e],0.125)
            rare=preference(item,edges,"rarity")
            if item["initial_residual_count"]==1:self.assertEqual(set(rare),set(f["mismatch"]))
            if item["initial_residual_count"]==3:self.assertEqual(set(rare),set(edges)-set(f["mismatch"]))
    def test_resume_full(self):
        c=Mock()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"result"
            r=run(out,max_new=5,client=c,progress=False)
            self.assertEqual(r["completed"],5)
            self.assertEqual(r["completed_families"],0)
            r=run(out,max_new=9,client=c,progress=False)
            self.assertEqual(r["completed"],14)
            self.assertEqual(r["completed_families"],1)
            r=run(out,max_new=0,client=c,progress=False)
            self.assertTrue(r["complete_valid"])
            self.assertEqual(len(c.calls),252)
            self.assertEqual(r["completed_families"],18)
            self.assertEqual(r["selection"]["initial_rarity_optimal"],18)
            self.assertEqual(r["api_usage"]["reported_token_totals"]["total_token_count"],2520)
            ms=r["all_stages"]
            for p in POLICIES:
                self.assertEqual(ms["evidence_exact"]["policy_mean"][p],1)
                self.assertAlmostEqual(ms["oracle_exact"]["policy_mean"][p],ms["information_determinate"]["policy_mean"][p])
            self.assertEqual(run(out,report_only=True),r)
            run(out,max_new=0,client=c,progress=False)
            self.assertEqual(len(c.calls),252)
            with self.assertRaises(ValueError): run(out,budget=4096,client=c,progress=False)
    def test_initial_failure_and_recovery(self):
        c=Mock();c.invalid_encode=True
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"result"
            r=run(out,max_new=14,client=c,progress=False)
            self.assertFalse(r["complete_valid"])
            self.assertEqual(r["attempt_statuses"],{"unusable":1,"ok":13})
            self.assertEqual(r["selection"]["valid_initial"],0)
            self.assertEqual(r["selection"]["valid_revision"],1)
            for s in ("1","2","3"):
                m=r["by_stage"][s]["valid_response"]["policy_mean"]
                self.assertEqual(m["model_frozen"],0)
                self.assertEqual(m["model_adaptive"],0 if s=="1" else 1)
    def test_api_error_and_version_guard(self):
        c=Mock()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"result";c.fail=True
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],0)
            self.assertIn("last_error",r)
            c.fail=False
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],1)
            c.model_version="CHANGED"
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],1)
            self.assertIn("last_error",r)

if __name__=="__main__": unittest.main(verbosity=2)
