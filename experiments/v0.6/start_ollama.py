"""Run PSC-AI v0.6 on this computer with Ollama. No API key, no cost.

First a short check: 24 questions where the correct counts are printed in the
prompt (12 families, densities 25% and 75%). A model that cannot pick the
smaller printed number there cannot tell us anything about the other prompts,
so the full run starts only if the check is passed.

count_audit is skipped without --think. Its prompt makes the model write out its
counting, which does not fit into the short output cap. --count-audit asks it anyway.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
from statistics import median
import sys
import time
from gemini_adapter import GeminiError
from ollama_adapter import Ollama
from psc_objective import ORDERS, ROLES, read_tasks, sha
from run_objective import manifest_for, parse_answer, run, write_json

PASS = 22  # of 24. Always picking the mismatch, the first or the retrieved record gives 12.


def check_tasks(tasks):
    """One question per family and density. Role and order rotate, so that each
    fixed habit (mismatch, first, retrieved) is right in exactly half of them."""
    chosen = []
    for i, family in enumerate(sorted({t["family_id"] for t in tasks})):
        for density in (1, 3):
            role, order = ROLES[i % 2], ORDERS[i // 2 % 2]
            chosen.append(next(t for t in tasks if t["variant"] == "provided_counts" and
                               (t["family_id"], t["density"], t["role"], t["order"]) == (family, density, role, order)))
    return chosen


def check(out, model, budget, client):
    tasks, dataset = read_tasks()
    m = manifest_for(dataset, model, budget, client, client.source)
    path = Path(out) / "check.json"
    rows = []
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["run_id"] != m["run_id"]:
            raise ValueError("Model or settings changed. Use a fresh --out directory.")
        rows = saved["answers"]
    path.parent.mkdir(parents=True, exist_ok=True)
    chosen = check_tasks(tasks)
    while True:
        if rows:
            correct = sum(r["correct"] for r in rows)
            result = {"run_id": m["run_id"], "model": m["model"], "settings": m["settings"],
                      "correct": correct, "completed": len(rows), "n": len(chosen),
                      "valid": sum(r["answer"] is not None for r in rows), "needed": PASS, "passed": correct >= PASS,
                      "median_seconds": median(r["elapsed_seconds"] for r in rows), "answers": rows}
            write_json(path, result)
        if len(rows) == len(chosen):
            return result
        t = chosen[len(rows)]
        start = time.monotonic()
        g = client.generate(model, t["prompt"], m["settings"], int(sha(t["family_id"])[:8], 16) % 2147483647)
        answer = parse_answer(g["response_text"], t) if g["done_reason"] == "stop" else None
        rows.append({"id": t["id"], "text": g["response_text"], "done_reason": g["done_reason"], "answer": answer,
                     "correct": answer is not None and answer["retain"] in t["optimal_edges"],
                     "metadata": g["metadata"], "elapsed_seconds": round(time.monotonic() - start, 3)})
        print(f"[check {len(rows)}/{len(chosen)}] {'ok' if rows[-1]['correct'] else 'wrong'} "
              f"{rows[-1]['elapsed_seconds']:.0f}s", flush=True)


def table(report):
    lines = ["", "Mismatch chosen (valid answers)  25%    50%    75%    | best choice (25% and 75%)"]
    for v, m in report["by_variant"].items():
        if not m["valid_response"]["correct"]:
            why = f"no readable answer in {m['completed']} (cut off or wrong format)" if m["completed"] else "not asked"
            lines.append(f"{v:<33}{why}")
            continue
        cells = []
        for k in ("1", "2", "3"):
            r = report["by_density"][k][v]["scar_choice_valid_only"]
            cells.append(f"{r['correct']}/{r['n']}".ljust(7))
        loss = m["non_tie_loss_all_attempted"]
        lines.append(f"{v:<33}{''.join(cells)}| {loss['n'] - loss['correct']}/{loss['n']}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="qwen3.5:9b")
    p.add_argument("--think", action="store_true", help="Let the model think first. Much slower.")
    p.add_argument("--num-predict", type=int, help="Output cap (default 512, or 8192 with --think)")
    p.add_argument("--out", help="Default: runs/<model>, plus -think")
    p.add_argument("--max-new", type=int, default=0, help="Stop after this many new questions; 0 = run to the end")
    p.add_argument("--check-only", action="store_true", help="Only the 24-question check")
    p.add_argument("--count-audit", action="store_true", help="Also ask count_audit without --think")
    p.add_argument("--force", action="store_true", help="Run everything even if the check fails")
    p.add_argument("--port", type=int, default=11434)
    a = p.parse_args()
    budget = a.num_predict or (8192 if a.think else 512)
    base = Path(a.out) if a.out else Path("runs") / (re.sub(r"[^\w.-]+", "-", a.model) + ("-think" if a.think else ""))
    try:
        client = Ollama(budget, a.think, port=a.port)
        client.pull(a.model)
        c = check(base, a.model, budget, client)
        print(f"Check: {c['correct']}/{c['n']} correct ({c['needed']} needed), {c['valid']} readable, "
              f"about {c['median_seconds']:.0f}s per question", flush=True)
        if not c["passed"] and not a.force:
            print("Not passed. The full run was not started. Try a larger model, or --think (much slower).")
            return 1
        if a.check_only:
            return 0
        skip = () if a.think or a.count_audit else ("count_audit",)
        done = base / "full" / "answers.jsonl"
        if done.exists():
            saved = [json.loads(line) for line in done.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            saved = []
        seen = {r["id"] for r in saved if r["status"] != "error"}
        left = sum(t["id"] not in seen and t["variant"] not in skip for t in read_tasks()[0])
        print(f"{len(seen)} questions already saved, {left} to go: roughly {left * c['median_seconds'] / 3600:.1f} hours. "
              "Ctrl+C stops; the same command continues from there.", flush=True)
        r = run(base / "full", a.model, budget, a.max_new, client=client, skip=skip)
    except (GeminiError, ValueError, OSError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped. Saved answers remain. The same command continues.", file=sys.stderr)
        return 130
    print(table(r))
    print(f"\nAnswered {r['completed']}, skipped {r.get('skipped', 0)}, remaining {r['remaining']} {r['attempt_statuses']}")
    print("Report:", base / "full" / "report.json")
    return 2 if r.get("last_error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
