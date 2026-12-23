"""Offline tests. Simulated clients only; nothing here is a model result."""
import json
from pathlib import Path
import re
import tempfile
import unittest
from rssi_sequence import DATASET, STEPS, arm_steps, build, calls, dataset_bytes, distance, families, read_tasks, value_at
from run_rssi import parse_answer, run


class Fake:
    """Answers by a fixed rule from the visible prompt."""

    def __init__(self, rule):
        self.rule = rule

    def require_model(self, name):
        return {"name": name}

    def generate(self, model, prompt, settings, seed):
        m = re.search(r"current estimate: (\S+)\.\nNew report: (\d+)\.", prompt)
        if m:
            estimate, reports = float(m[1]), [int(m[2])]
        else:
            estimate = int(re.search(r"replaced it: (\d+)\.", prompt)[1])
            reports = [int(x) for x in re.findall(r"^\d+\. (\d+)$", prompt, re.M)]
        for x in reports:
            estimate = self.rule(estimate, x)
        text = estimate if isinstance(estimate, str) else json.dumps({"estimate": estimate})
        return {"response_text": text, "done_reason": "stop", "metadata": {}}


def outcome(rule):
    with tempfile.TemporaryDirectory() as t:
        return run(Path(t) / "r", Fake(rule), "fake", progress=False)


class Dataset(unittest.TestCase):
    def test_saved_dataset_is_the_generated_one(self):
        self.assertEqual(DATASET.read_bytes(), dataset_bytes(build()))
        self.assertEqual(sum(map(calls, read_tasks()[0])), 1992)

    def test_order_arms_share_reports_and_last_report(self):
        for f in families():
            arms = {a: arm_steps(a, f) for a in ("descending", "ascending", "shuffled", "reversed")}
            for steps in arms.values():
                self.assertEqual(sorted(steps), list(range(1, STEPS + 1)))
            self.assertEqual({arms[a][-1] for a in ("descending", "ascending", "shuffled")}, {STEPS})
            self.assertEqual(arms["descending"], arms["reversed"][::-1])

    def test_distance(self):
        for t in build():
            self.assertEqual(distance(t, t["reference"]), 0)
            self.assertEqual(distance(t, t["anchor"]), 1)
            if t["arm"] == "descending":
                self.assertEqual([round(distance(t, x) * STEPS) for x in t["reports"]], list(range(1, 13)))


class Parsing(unittest.TestCase):
    def test_answers(self):
        self.assertEqual(parse_answer('```json\n{"estimate": 5}\n```'), 5)
        self.assertEqual(parse_answer('{"estimate": 5.5}'), 5.5)
        for bad in ("5", '{"estimate": "5"}', '{"estimate": true}', '{"estimate": NaN}', '{"estimate": 5, "x": 1}', ""):
            self.assertIsNone(parse_answer(bad))


class Rules(unittest.TestCase):
    """The primary contrasts must tell known update rules apart."""

    def decisions(self, rule):
        return [p["decision"] for p in outcome(rule)["primary"].values()]

    def test_gate_reaches_the_old_value_only_over_the_bridge(self):
        # RSSI-like gate: accept only reports within 1.5 bridge steps of the estimate.
        for f in families():
            final = {}
            for arm in ("descending", "ascending", "repeat_old"):
                b = f["reference"]
                for k in arm_steps(arm, f):
                    x = value_at(f, k)
                    b = x if abs(x - b) <= 1.5 * f["step"] else b
                final[arm] = b
            self.assertEqual(final, {"descending": f["anchor"], "ascending": value_at(f, 1), "repeat_old": f["reference"]})

    def test_ignoring_and_copying_show_no_difference(self):
        self.assertEqual(self.decisions(lambda b, x: b), ["no difference detected"] * 2)
        self.assertEqual(self.decisions(lambda b, x: x), ["no difference detected"] * 2)

    def test_averaging_goes_against_rssi_in_p2(self):
        history, recursive = self.decisions(lambda b, x: b + (x - b) / 4)
        self.assertEqual(history, "difference detected, in the RSSI direction")
        self.assertEqual(recursive, "difference detected, against the RSSI direction")

    def test_unusable_answers_are_inconclusive(self):
        r = outcome(lambda b, x: "no idea")
        self.assertEqual(r["statuses"], {"unusable": 1992})
        self.assertTrue(all(p["decision"].startswith("inconclusive") for p in r["primary"].values()))


class Resume(unittest.TestCase):
    def test_resume_matches_one_run_and_tampering_fails(self):
        rule = lambda b, x: round((b + x) / 2)
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / "a", Path(t) / "b"
            whole = run(a, Fake(rule), "fake", progress=False)
            run(b, Fake(rule), "fake", max_new=500, progress=False)
            self.assertEqual(run(b, Fake(rule), "fake", progress=False), whole)
            self.assertEqual(run(b, report_only=True), whole)
            log = b / "answers.jsonl"
            lines = log.read_text("utf-8").splitlines()
            lines[3], lines[4] = lines[4], lines[3]
            log.write_text("\n".join(lines) + "\n", "utf-8")
            with self.assertRaises(ValueError):
                run(b, report_only=True)


if __name__ == "__main__":
    unittest.main()
