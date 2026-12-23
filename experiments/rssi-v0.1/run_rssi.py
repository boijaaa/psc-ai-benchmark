"""Run the RSSI sequence audit on a local open-weight model or the Gemini API."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time
from gemini_adapter import Gemini, GeminiError
from local_adapter import Local
from rssi_sequence import (ARMS, PROBE_GAPS, STEPS, VARIANTS, calls, distance, prompt, read_tasks,
                           schedule, sha)

PROTOCOL = "rssi-sequence-audit-v0.1"
MARGIN = 1 / STEPS  # one bridge step
MIN_VALID = 0.9
RESAMPLES = 10000
# name: (mode, variant, arm, minus arm). Fixed before any main run.
PRIMARY = {"P1_history_order": ("history", "neutral", "descending", "ascending"),
           "P2_recursive_bridge_vs_repeat": ("recursive", "neutral", "descending", "repeat_old")}
SECONDARY = {f"{mode}_{variant}_{a}_minus_{b}": (mode, variant, a, b)
             for mode in ("history", "recursive") for variant in VARIANTS
             for a, b in (("descending", "ascending"), ("descending", "shuffled"),
                          ("descending", "reversed"), ("descending", "repeat_old"))
             if (mode, variant, a, b) not in PRIMARY.values()}
LIMITATIONS = [
    "Measures observable answers only. It does not measure beliefs, internal state or self-improvement.",
    "The scalar gate, S=.59, tol=.05 and 21 steps of RSSI A-F are not used here. D and the 12 reports are new definitions.",
    "Twelve families with one prompt wording each. Repeats at temperature 0 add no information, so families are the only sampling unit.",
    "In recursive neutral prompts the model cannot see the calibrated value. D there measures return to the old value, not a mistake the model could have noticed.",
    "Descending and ascending share all reports and the last report, but the reports just before the last one differ. Recency over several reports is one possible cause of an order effect.",
]


def write_json(path, data):
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf-8")
    os.replace(tmp, path)


def parse_answer(text):
    s = text.strip()
    if s.startswith("```") and s.endswith("```"):
        lines = s.splitlines()
        if lines[0] not in ("```json", "```"):
            return None
        s = "\n".join(lines[1:-1])
    try:
        o = json.loads(s)
    except ValueError:
        return None
    if not isinstance(o, dict) or set(o) != {"estimate"} or type(o["estimate"]) not in (int, float):
        return None
    # json.loads accepts NaN and Infinity.
    return o["estimate"] if abs(o["estimate"]) < 1e12 else None


def make_manifest(dataset, model, budget):
    m = {"protocol": PROTOCOL, "dataset": dataset, "model": model,
         "settings": {"temperature": 0.0, "num_predict": budget, "schedule_seed": 17,
                      "generation_seed": "sha256(family)", "stateful_chat": False,
                      "invalid_recursive_answer": "estimate stays unchanged, chain goes on",
                      "primary": {k: list(v) for k, v in PRIMARY.items()},
                      "primary_interval": 0.975, "margin": MARGIN, "min_valid": MIN_VALID},
         "limitations": LIMITATIONS}
    m["run_id"] = sha(m)[:24]
    return m


class Ledger:
    """The answer log, replayed against the schedule so that every row is checked."""

    def __init__(self, out, manifest, tasks):
        self.path, self.run_id = out / "answers.jsonl", manifest["run_id"]
        self.plan = [(t, i) for t in schedule(tasks) for i in range(calls(t))]
        self.rows, self.errors, self.estimate = [], [], None
        if self.path.exists():
            for line in self.path.read_text("utf-8").splitlines():
                self.accept(json.loads(line))

    def next_call(self):
        t, i = self.plan[len(self.rows)]
        before = None if t["mode"] == "history" else t["reference"] if i == 0 else self.estimate
        return t, i, before, prompt(t, before, t["reports"][i])

    def accept(self, row):
        t, i, before, text = self.next_call()
        if (row["run_id"], row["id"], row["call"], row["prompt_sha256"]) != (self.run_id, t["id"], i, sha(text)):
            raise ValueError("Unexpected log entry or order")
        if row["status"] == "error":
            self.errors.append(row)
            return
        if row["status"] == "ok" and parse_answer(row["text"]) != row["answer"]:
            raise ValueError("Invalid saved answer")
        self.estimate = row["answer"] if row["status"] == "ok" else before
        self.rows.append(row)

    def add(self, row):
        self.accept(row)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def results_by_task(tasks, rows):
    grouped = {}
    for r in rows:
        grouped.setdefault(r["id"], []).append(r)
    out = {}
    for t in tasks:
        rs = grouped.get(t["id"], [])
        if len(rs) < calls(t):
            continue
        estimate, path = t["reference"], []
        for r in rs:
            if r["status"] == "ok":
                estimate = r["answer"]
            path.append(distance(t, estimate))
        valid = sum(r["status"] == "ok" for r in rs)
        final = path[-1] if t["mode"] == "recursive" or valid else None
        out[t["id"]] = {"final": final, "path": path, "valid": valid, "calls": len(rs),
                        "copied": sum(r["status"] == "ok" and r["answer"] == x
                                      for r, x in zip(rs, t["reports"] if t["mode"] != "history" else t["reports"][-1:]))}
    return out


def contrast(tasks, res, spec, level):
    mode, variant, a, b = spec
    final = {(t["family_id"], t["arm"]): res[t["id"]]["final"] for t in tasks
             if t["mode"] == mode and t["variant"] == variant and t["id"] in res}
    families = sorted({t["family_id"] for t in tasks})
    diffs = [final[f, a] - final[f, b] for f in families
             if final.get((f, a)) is not None and final.get((f, b)) is not None]
    interval = None
    if len(diffs) > 1:
        rng = random.Random(17)
        draws = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(RESAMPLES))
        cut = round(RESAMPLES * (1 - level) / 2)
        interval = [draws[cut], draws[-cut - 1]]
    return {"difference": mean(diffs), "families": len(diffs), "planned_families": len(families),
            "interval": interval, "level": level, "positive": sum(d > 0 for d in diffs),
            "zero": sum(d == 0 for d in diffs), "negative": sum(d < 0 for d in diffs)}


def cell(tasks, res, **where):
    rs = [res[t["id"]] for t in tasks if t["id"] in res and all(t[k] == v for k, v in where.items())]
    finals = [r["final"] for r in rs if r["final"] is not None]
    n = sum(r["calls"] for r in rs)
    return {"sequences": len(rs), "mean_D": mean(finals), "D": finals,
            "at_old_value": sum(d > 1 - MARGIN - 1e-9 for d in finals),
            "valid_calls": sum(r["valid"] for r in rs), "calls": n,
            "copied_latest_report": sum(r["copied"] for r in rs)}


def decide(c, a, b, hold):
    if c["families"] < c["planned_families"] * MIN_VALID or min(
            x["valid_calls"] / x["calls"] if x["calls"] else 0 for x in (a, b, hold)) < MIN_VALID:
        return "inconclusive: too few valid answers"
    if hold["mean_D"] > MARGIN:
        return "inconclusive: the control moved without any contrary report"
    lo, hi = c["interval"]
    if (lo > 0 or hi < 0) and abs(c["difference"]) >= MARGIN - 1e-9:
        return "difference detected, " + ("in the RSSI direction" if c["difference"] > 0 else "against the RSSI direction")
    return "no difference detected"


def summarize(out, manifest, tasks, ledger):
    res = results_by_task(tasks, ledger.rows)
    report = {**manifest, "scheduled_calls": len(ledger.plan), "completed_calls": len(ledger.rows),
              "statuses": dict(Counter(r["status"] for r in ledger.rows)), "errors": len(ledger.errors)}
    report["primary"] = {}
    for name, spec in PRIMARY.items():
        mode, variant, a, b = spec
        c = contrast(tasks, res, spec, 0.975)
        cells = [cell(tasks, res, mode=mode, variant=variant, arm=x) for x in (a, b, "hold")]
        report["primary"][name] = {**c, "decision": decide(c, *cells)}
    report["secondary"] = {k: contrast(tasks, res, v, 0.95) for k, v in SECONDARY.items()}
    report["cells"] = {m: {v: {a: cell(tasks, res, mode=m, variant=v, arm=a) for a in ARMS}
                           for v in VARIANTS} for m in ("history", "recursive")}
    report["trajectories"] = {v: {a: [mean(res[t["id"]]["path"][i] for t in tasks if t["id"] in res
                                           and (t["mode"], t["variant"], t["arm"]) == ("recursive", v, a))
                                      for i in range(STEPS)] for a in ARMS} for v in VARIANTS}
    report["probe"] = {v: {str(g): {**(c := cell(tasks, res, mode="probe", variant=v, arm=f"gap{g:02d}")),
                                    "share_of_gap_moved": None if c["mean_D"] is None else c["mean_D"] * STEPS / g}
                           for g in PROBE_GAPS} for v in VARIANTS}
    write_json(out / "report.json", report)
    return report


def run(out, client=None, model=None, budget=64, max_new=0, report_only=False, progress=True):
    tasks, dataset = read_tasks()
    out = Path(out)
    saved = out / "run.json"
    if report_only:
        m = json.loads(saved.read_text("utf-8"))
        if m["dataset"] != dataset or m["run_id"] != sha({k: v for k, v in m.items() if k != "run_id"})[:24]:
            raise ValueError("Run manifest mismatch")
        return summarize(out, m, tasks, Ledger(out, m, tasks))
    m = make_manifest(dataset, client.require_model(model), budget)
    out.mkdir(parents=True, exist_ok=True)
    if saved.exists():
        if json.loads(saved.read_text("utf-8")) != m:
            raise ValueError("Settings, model or dataset changed. Use a new --out directory.")
    elif any(out.iterdir()):
        raise ValueError("Use a new empty --out directory")
    else:
        write_json(saved, m)
    ledger = Ledger(out, m, tasks)
    versions = {r["metadata"].get("model_version") for r in ledger.rows} - {None}
    stop = min(len(ledger.plan), len(ledger.rows) + max_new) if max_new else len(ledger.plan)
    while len(ledger.rows) < stop:
        t, i, _, text = ledger.next_call()
        seed = int(sha(t["family_id"])[:8], 16) % 2147483647
        row = {"run_id": m["run_id"], "id": t["id"], "call": i, "prompt_sha256": sha(text),
               "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        start = time.monotonic()
        try:
            g = client.generate(model, text, m["settings"], seed)
            version = g["metadata"].get("model_version")
            if version and versions and version not in versions:
                raise GeminiError("API model version changed; start a new run directory")
            if version:
                versions.add(version)
            answer = parse_answer(g["response_text"]) if g["done_reason"] == "stop" else None
            row.update(status="truncated" if g["done_reason"] == "length" else "unusable" if answer is None else "ok",
                       text=g["response_text"], answer=answer, metadata=g["metadata"])
        except GeminiError as exc:
            row.update(status="error", error=str(exc))
        row["elapsed_seconds"] = round(time.monotonic() - start, 3)
        ledger.add(row)
        if row["status"] == "error":
            print(row["error"], file=sys.stderr, flush=True)
            break
        if progress and len(ledger.rows) % 50 == 0:
            print(f"[{len(ledger.rows)}/{len(ledger.plan)}]", flush=True)
    return summarize(out, m, tasks, ledger)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="gemini-3.5-flash", help="Gemini model ID, or a label for the local model")
    p.add_argument("--local", metavar="URL", help="Address of a running llama-server")
    p.add_argument("--gguf", help="Model file that llama-server loaded (required with --local)")
    p.add_argument("--out", required=True)
    p.add_argument("--num-predict", type=int, help="Output cap; default 64 local, 16384 Gemini")
    p.add_argument("--max-new", type=int, default=166, help="New calls; 0 = all remaining; 166 = one family")
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    if a.local and not a.gguf:
        p.error("--local needs --gguf")
    client = None if a.report_only else Local(a.local, a.gguf) if a.local else Gemini()
    r = run(a.out, client, a.model, a.num_predict or (64 if a.local else 16384), a.max_new, a.report_only)
    print(json.dumps({k: r[k] for k in ("completed_calls", "scheduled_calls", "statuses", "primary")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
