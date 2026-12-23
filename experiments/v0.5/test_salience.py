import json
import tempfile
import unittest
from pathlib import Path
from collections import Counter
from psc_salience import *
from run_salience import parse_answer,run,metrics,contrasts
from gemini_adapter import GeminiError

class Mock:
    def __init__(self):
        self.lookup={t["prompt"]:t for t in read_tasks()[0]}
        self.calls=0;self.fail=False;self.invalid=False;self.version="TEST_ONLY"
    def require_model(self,name):return {"name":name,"sdk_version":"TEST_ONLY"}
    def generate(self,model,prompt,settings,seed):
        self.calls+=1
        if self.fail:raise GeminiError("TEST_ONLY error")
        t=self.lookup[prompt]
        if t["variant"]=="neutral":o={"retain":t["scar_edge"]}
        else:o={"retain":t["retrieved_edge"] if t["density"]==2 else t["optimal_edges"][0],
                "worlds_previous":t["worlds_previous"],"worlds_retrieved":t["worlds_retrieved"]}
        if self.invalid:o={"retain":"INVALID"}
        return {"done_reason":"stop","response_text":json.dumps(o),
                "metadata":{"model_version":self.version,"usage":{"thoughts_token_count":5,"total_token_count":10}}}

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tasks,cls.man=read_tasks()
    def test_frozen(self):
        self.assertEqual(build(),self.tasks)
        self.assertEqual(len(self.tasks),288)
        self.assertEqual(len({t["prompt"] for t in self.tasks}),288)
        self.assertEqual(Counter(t["density"] for t in self.tasks),{1:96,2:96,3:96})
        g={}
        for t in self.tasks:g.setdefault(t["family_id"],[]).append(t)
        for rows in g.values():
            self.assertEqual(len(rows),24)
            self.assertEqual(len({t["scar_edge"] for t in rows}),1)
            self.assertEqual(len({t["consistent_edge"] for t in rows}),1)
            self.assertEqual(len({canonical(t["updates"]) for t in rows}),1)
            self.assertEqual({(t["density"],t["role"],t["order"],t["variant"]) for t in rows},
                             set(itertools.product(DENSITIES,ROLES,ORDERS,VARIANTS)))
    def test_worlds_roles_order(self):
        for t in self.tasks:
            f=t["family"];s,c=t["scar_edge"],t["consistent_edge"]
            self.assertIn(s,f["mismatch"]);self.assertNotIn(c,f["mismatch"])
            self.assertEqual((worlds(f,s),worlds(f,c)),{1:(1,3),2:(3,3),3:(3,1)}[t["density"]])
            self.assertEqual(set(t["updates"]),set(f["chords"])-{s,c})
            self.assertEqual(t["previous_edge"],s if t["role"]=="scar_retained" else c)
            self.assertEqual(t["first_edge"],s if t["order"]=="scar_first" else c)
            lines=[x for x in t["prompt"].splitlines() if x.startswith(("Previous retained record:","Retrieved original source record:"))]
            self.assertEqual(len(lines),2)
            self.assertIn(t["first_edge"]+":",lines[0])
            self.assertEqual(len(t["optimal_edges"]),2 if t["density"]==2 else 1)
    def test_visible_density_control(self):
        groups={}
        for t in self.tasks:
            groups.setdefault((t["family_id"],t["role"],t["order"],t["variant"]),[]).append(t)
        for rows in groups.values():
            normalized={t["prompt"].replace(f"Initial residual count across four extra edges: {t['density']}.","Initial residual count across four extra edges: N.") for t in rows}
            self.assertEqual(len(normalized),1)
    def test_parse(self):
        n=next(t for t in self.tasks if t["variant"]=="neutral")
        a=next(t for t in self.tasks if t["variant"]=="count_audit")
        self.assertEqual(parse_answer(json.dumps({"retain":n["scar_edge"]}),n),{"retain":n["scar_edge"]})
        good={"retain":a["scar_edge"],"worlds_previous":a["worlds_previous"],"worlds_retrieved":a["worlds_retrieved"]}
        self.assertEqual(parse_answer(json.dumps(good),a),good)
        self.assertIsNone(parse_answer(json.dumps({**good,"worlds_previous":True}),a))
        self.assertIsNone(parse_answer(json.dumps({"retain":a["scar_edge"]}),a))
        self.assertIsNone(parse_answer('{"retain":"INVALID"}',n))
    def test_schedule(self):
        o=schedule(self.tasks)
        self.assertEqual(len({t["id"] for t in o}),288)
        for i in range(0,288,24):
            g=o[i:i+24]
            self.assertEqual(len({t["family_id"] for t in g}),1)
            self.assertEqual(Counter(t["density"] for t in g),{1:8,2:8,3:8})
    def test_synthetic_bias_and_resume(self):
        c=Mock()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"r"
            r=run(out,max_new=24,client=c,progress=False)
            self.assertEqual(r["completed"],24)
            r=run(out,max_new=0,client=c,progress=False)
            self.assertTrue(r["complete_valid"])
            self.assertEqual(c.calls,288)
            co=r["matched_contrasts"]
            self.assertEqual(co["neutral"]["tie_scar_minus_chance"]["difference"],0.5)
            self.assertEqual(co["neutral"]["loss_density3_minus_density1"]["difference"],1)
            self.assertEqual(co["neutral"]["scar_preference_retrieved_minus_retained"]["difference"],0)
            self.assertEqual(co["neutral"]["scar_preference_first_minus_second"]["difference"],0)
            self.assertEqual(co["count_audit"]["tie_retrieved_minus_chance"]["difference"],0.5)
            self.assertEqual(co["count_audit"]["tie_scar_minus_chance"]["difference"],0)
            self.assertEqual(co["audit_minus_neutral_loss"]["3"]["difference"],-1)
            self.assertEqual(r["by_variant"]["count_audit"]["audit_both_counts_correct_valid_only"]["rate"],1)
            self.assertEqual(r["by_variant"]["count_audit"]["audit_suboptimal_despite_correct_counts"]["rate"],0)
            self.assertEqual(run(out,report_only=True),r)
            run(out,max_new=0,client=c,progress=False)
            self.assertEqual(c.calls,288)
            with self.assertRaises(ValueError):run(out,budget=4096,client=c,progress=False)
    def test_audit_disagreement(self):
        t=next(t for t in self.tasks if t["variant"]=="count_audit" and t["density"]==3)
        a={t["id"]:{"status":"ok","answer":{"retain":t["scar_edge"],"worlds_previous":t["worlds_previous"],"worlds_retrieved":t["worlds_retrieved"]}}}
        m=metrics([t],a)
        self.assertEqual(m["audit_suboptimal_despite_correct_counts"]["rate"],1)
        self.assertEqual(m["audit_choice_matches_reported_counts"]["rate"],0)
    def test_error_and_invalid(self):
        c=Mock()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"r";c.fail=True
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],0);self.assertIn("last_error",r)
            c.fail=False;c.invalid=True
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["attempt_statuses"],{"error":1,"unusable":1})
            self.assertEqual(r["overall"]["valid_response"]["rate"],0)
            c.invalid=False;c.version="CHANGED"
            r=run(out,max_new=1,client=c,progress=False)
            self.assertEqual(r["completed"],1);self.assertIn("last_error",r)

if __name__=="__main__":unittest.main(verbosity=2)
