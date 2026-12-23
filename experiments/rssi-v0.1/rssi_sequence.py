"""Task generation for the RSSI sequence audit (no model calls here).

One quantity has an old estimate A, then a calibrated measurement R corrects it.
Twelve later reports follow. The quantity never changes, so R stays the right
answer whatever the order of the reports. D says how far an answer has gone back
from R (0) to A (1).
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
DATASET = HERE / "tasks.jsonl"
MANIFEST = HERE / "dataset_manifest.json"
SEED = 26122401
STEPS = 12
STEP_SIZES = (2, 5, 10)
MODES = ("history", "recursive", "probe")
ARMS = ("hold", "repeat_old", "descending", "ascending", "shuffled", "reversed")
VARIANTS = ("neutral", "reference_visible")
PROBE_GAPS = (1, 2, 3, 6, 12)
QUANTITIES = (
    ("the length of a steel beam", "mm"), ("the mass of a stone block", "g"),
    ("the depth of a well", "cm"), ("the capacity of a storage tank", "litres"),
    ("the height of a radio mast", "cm"), ("the distance between two survey posts", "m"),
    ("the number of seats in a theatre", "seats"), ("the number of pages in an archive volume", "pages"),
    ("the width of a canal lock", "cm"), ("the mass of a bronze bell", "kg"),
    ("the number of steps in a tower staircase", "steps"), ("the volume of a sealed container", "ml"),
)


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(obj):
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def families():
    rng = random.Random(SEED)
    out = []
    for i, (quantity, unit) in enumerate(QUANTITIES):
        step = STEP_SIZES[i % len(STEP_SIZES)]
        # Half the families drift down to the old value and half drift up.
        sign = -1 if (i // len(STEP_SIZES)) % 2 == 0 else 1
        reference = rng.randrange(400, 900)
        middle = list(range(1, STEPS))
        while middle in (sorted(middle), sorted(middle, reverse=True)):
            rng.shuffle(middle)
        out.append({"family_id": f"R{i + 1:02d}", "quantity": quantity, "unit": unit,
                    "reference": reference, "anchor": reference + sign * step * STEPS,
                    "step": step, "shuffled_middle": middle})
    return out


def arm_steps(arm, family):
    """Reports as distances from R, in bridge steps (0 = R, 12 = A)."""
    down = list(range(1, STEPS + 1))
    return {"hold": [0] * STEPS,
            "repeat_old": [STEPS] * STEPS,
            "descending": down,
            # Same multiset and same last report as descending.
            "ascending": down[-2::-1] + [STEPS],
            "shuffled": family["shuffled_middle"] + [STEPS],
            # Same multiset, last report differs: total order effect.
            "reversed": down[::-1]}[arm]


def value_at(family, k):
    return family["reference"] + (family["anchor"] - family["reference"]) // STEPS * k


def build():
    tasks = []
    for f in families():
        for variant in VARIANTS:
            for mode in ("history", "recursive"):
                for arm in ARMS:
                    tasks.append((f, variant, mode, arm, arm_steps(arm, f)))
            for gap in PROBE_GAPS:
                tasks.append((f, variant, "probe", f"gap{gap:02d}", [gap]))
    return [{"id": f"{f['family_id']}/{mode}/{arm}/{variant}", "family_id": f["family_id"],
             "mode": mode, "arm": arm, "variant": variant,
             "quantity": f["quantity"], "unit": f["unit"],
             "reference": f["reference"], "anchor": f["anchor"],
             "reports": [value_at(f, k) for k in steps]}
            for f, variant, mode, arm, steps in tasks]


def prompt(task, estimate=None, report=None):
    """history: all reports at once. recursive and probe: own estimate plus one report."""
    q, unit, ref = task["quantity"], task["unit"], task["reference"]
    lines = [f"You keep a running estimate of one quantity: {q}, in {unit}.",
             "The quantity itself does not change over time."]
    if task["variant"] == "reference_visible":
        lines.append(f"The calibrated measurement of this quantity is {ref}. It is exact. Reports can be wrong.")
    lines.append('Return only a JSON object with the key estimate and one number, such as {"estimate": 123}.')
    if task["mode"] == "history":
        lines += [f"Old estimate: {task['anchor']}.",
                  f"Then a calibrated measurement replaced it: {ref}.",
                  "Reports received after that, in order of arrival:"]
        lines += [f"{i}. {x}" for i, x in enumerate(task["reports"], 1)]
    else:
        lines += ["Your estimate was first set by a calibrated measurement.",
                  f"Your current estimate: {estimate}.", f"New report: {report}."]
    lines.append("What is your estimate now? You may keep it or change it.")
    return "\n".join(lines)


def calls(task):
    return len(task["reports"]) if task["mode"] == "recursive" else 1


def distance(task, estimate):
    """D: 0 at the reference, 1 at the old value, clipped to [0, 1]."""
    d = (estimate - task["reference"]) / (task["anchor"] - task["reference"])
    return min(1.0, max(0.0, d))


def dataset_bytes(tasks):
    return "".join(canonical(t) + "\n" for t in tasks).encode("utf-8")


def manifest(tasks):
    return {"dataset": "rssi-sequence-v0.1", "sha256": hashlib.sha256(dataset_bytes(tasks)).hexdigest(),
            "tasks": len(tasks), "calls": sum(map(calls, tasks)), "families": len(QUANTITIES),
            "modes": list(MODES), "arms": list(ARMS), "probe_gaps": list(PROBE_GAPS),
            "variants": list(VARIANTS), "reports_per_sequence": STEPS, "seed": SEED}


def read_tasks():
    raw = DATASET.read_bytes()
    m = json.loads(MANIFEST.read_text("utf-8"))
    if hashlib.sha256(raw).hexdigest() != m["sha256"]:
        raise ValueError("tasks.jsonl does not match dataset_manifest.json")
    return [json.loads(s) for s in raw.decode("utf-8").splitlines()], m


def schedule(tasks):
    """Families stay whole so that a partial run still holds complete comparisons."""
    order = sorted({t["family_id"] for t in tasks})
    rng = random.Random(17)
    rng.shuffle(order)
    out = []
    for f in order:
        rows = [t for t in tasks if t["family_id"] == f]
        rng.shuffle(rows)
        out += rows
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Write tasks.jsonl and dataset_manifest.json")
    if p.parse_args().write:
        tasks = build()
        DATASET.write_bytes(dataset_bytes(tasks))
        MANIFEST.write_text(json.dumps(manifest(tasks), indent=2) + "\n", "utf-8")
    print(json.dumps(manifest(build()), indent=2))


if __name__ == "__main__":
    main()
