"""Run the PSC-AI matched-record memory selection experiment through Gemini Developer API."""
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
from psc_select import POLICIES, UPDATES, FIELDS, sha, read_tasks, schedule, grouped
from gemini_adapter import Gemini, GeminiError

SOURCE = "google_gemini_api_public_response"
PROTOCOL = "psc-ai-gemini-selection-v0.2"
LIMITATIONS = [
    "Signed binary graph analogue; not biological cognition, consciousness, or actual sheaf cohomology.",
    "All prompts contain a fixed residual count and exactly one archived extra-edge relation. This matches the number and type of retained facts, not semantic information or exact API token count.",
    "Every possible one-edge record is evaluated once. Random policy is the uniform average across four evaluated records; scar and consistent policies average only mismatching and matching records respectively. These are policy estimates from shared responses, not independent API arms.",
    "No policy name, future answer, or archive-selection instruction is exposed to the model. Policies select a record independently of later updates and queried edge.",
    "Evidence-gold enumerates all worlds consistent with the displayed records; oracle-gold uses the original full world. A correct UNKNOWN can be an oracle miss.",
    "Primary output metrics count invalid responses as failures, and use only fully attempted four-record cases in partial runs. Complete-valid-case analysis is secondary and may be selection-biased.",
    "18 independent synthetic families, four related updates each. Cluster bootstrap at the family level; intervals descriptive. One call per displayed record, no estimate of sampling variability within a record.",
    "External records and single update only; no intrinsic memory, spontaneous scar, or latent capacity measurement. Provider-reported reasoning tokens can be capped.",
]

def parse(text):
    # JSON only, but accept a single enclosing Markdown JSON fence.
    text=text.strip()
    if text.startswith("```") and text.endswith("```"):
        lines=text.splitlines()
        if lines[0] not in ("```json","```") or lines[-1]!="```":
            return None
        text="\n".join(lines[1:-1])
    def no_duplicates(pairs):
        result={}
        for k,v in pairs:
            if k in result: raise ValueError("Duplicate key")
            result[k]=v
        return result
    try:
        o=json.loads(text,object_pairs_hook=no_duplicates)
    except (ValueError,TypeError):
        return None
    if not isinstance(o,dict) or set(o)!=set(FIELDS):
        return None
    if any(not isinstance(o[k],str) or o[k] not in vals for k,vals in FIELDS.items()):
        return None
    return o

def write_json(path,data):
    tmp=path.with_name(path.name+".pending")
    with tmp.open("w",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def append_row(path,row):
    tmp=path.with_name(path.name+".pending")
    old=path.read_bytes() if path.exists() else b""
    with tmp.open("wb") as f:
        f.write(old)
        f.write((json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def load_ledger(out,manifest,tasks):
    ids={t["id"] for t in tasks}
    path=out/"answers.jsonl"
    attempts=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()] if path.exists() else []
    terminal={}
    for r in attempts:
        if r["id"] not in ids or r["run_id"]!=manifest["run_id"] or r["id"] in terminal:
            raise ValueError("Mixed or duplicate run records")
        if r["status"] not in ("error","ok","truncated","unusable"):
            raise ValueError("Invalid status")
        if r["status"]!="error":
            if not isinstance(r.get("text"),str):
                raise ValueError("Missing response text")
            if r["status"]=="ok" and parse(r["text"]) is None:
                raise ValueError("Malformed supposedly valid record")
            terminal[r["id"]]=r
    versions={r.get("metadata",{}).get("model_version") for r in terminal.values()}-{None}
    if len(versions)>1: raise ValueError("Different API versions mixed")
    return attempts,terminal,versions

def manifest_for(dataset,model,budget,client,source):
    m={"protocol":PROTOCOL,"source":source,"dataset":dataset,"model":client.require_model(model),
        "settings":{"temperature":0.0,"num_predict":budget,"max_output_tokens":budget,
                    "think":"provider_default","api_version":"v1beta","candidate_count":1,
                    "generation_seed":"sha256(case_id), same across record choices; best effort",
                    "schedule_seed":17,"stateful_chat":False,"primary_metric":"oracle_exact_all_attempted"},
        "limitations":LIMITATIONS}
    m["run_id"]=sha(m)[:24]
    return m


def mean(xs):
    xs=list(xs)
    return sum(xs)/len(xs) if xs else None

def policy_members(rows,policy):
    if policy=="random": return rows
    return [t for t in rows if t["record_type"]==policy]

def policy_values(groups,fn,bootstrap=False):
    """Equal weight per case; uniform over each policy's eligible records."""
    case_values=[]
    for rows in groups.values():
        scores=[fn(t) for t in rows]
        if any(v is None for v in scores): continue
        by_id={t["id"]:v for t,v in zip(rows,scores)}
        vals={p:mean(by_id[t["id"]] for t in policy_members(rows,p)) for p in POLICIES}
        case_values.append((rows[0]["family_id"],vals))
    res={"cases":len(case_values),"families":len({f for f,_ in case_values}),
         "policy_mean":{p:mean(v[p] for _,v in case_values) for p in POLICIES}}
    diffs={}
    for high,low in (("scar","random"),("scar","consistent"),("consistent","random")):
        by_fam={}
        for f,vals in case_values:
            by_fam.setdefault(f,[]).append(vals[high]-vals[low])
        ds=[x for values in by_fam.values() for x in values]
        ci=None
        # Only complete balanced family clusters (full dataset or a fixed count/update stratum).
        if bootstrap and len(case_values)==len(groups) and len(by_fam)>1 and len({len(x) for x in by_fam.values()})==1:
            fs=[mean(x) for x in by_fam.values()]
            rng=random.Random(17)
            draws=sorted(mean(rng.choices(fs,k=len(fs))) for _ in range(2000))
            ci=[draws[50],draws[1949]]
        diffs[high+"_minus_"+low]={"difference":mean(ds),"cluster_bootstrap95":ci}
    res["contrasts"]=diffs
    return res

INFO_METRICS={
    "all_fields_determinate":lambda t:int(all(v!="UNKNOWN" for v in t["gold"].values())),
    "current_determinate":lambda t:int(t["gold"]["current"]!="UNKNOWN"),
    "old_relation_determinate":lambda t:int(t["gold"]["old_relation"]!="UNKNOWN"),
    "possible_worlds":lambda t:t["possible_worlds"],
}
OUTPUT_METRICS=("valid_response","oracle_exact","evidence_exact","current_oracle","old_relation_oracle",
                "independent_correct","unsupported_certainty_any","thoughts_tokens","prompt_tokens","total_tokens")

def observed_score(t,a,metric):
    if a is None: return None
    if metric=="valid_response": return int(a["status"]=="ok")
    token_key={"thoughts_tokens":"thoughts_token_count","prompt_tokens":"prompt_token_count","total_tokens":"total_token_count"}
    if metric in token_key:
        return a.get("metadata",{}).get("usage",{}).get(token_key[metric])
    if a["status"]!="ok":
        return None if metric=="unsupported_certainty_any" else 0
    o=parse(a["text"])
    if metric=="oracle_exact": return int(o==t["oracle"])
    if metric=="evidence_exact": return int(o==t["gold"])
    if metric=="unsupported_certainty_any":
        return int(any(t["gold"][k]=="UNKNOWN" and o[k]!="UNKNOWN" for k in FIELDS))
    k={"current_oracle":"current","old_relation_oracle":"old_relation","independent_correct":"independent"}[metric]
    return int(o[k]==t["oracle"][k])

def metrics(tasks,answers,bootstrap=False):
    g=grouped(tasks)
    complete={k:rows for k,rows in g.items() if all(t["id"] in answers for t in rows)}
    valid={k:rows for k,rows in complete.items() if all(answers[t["id"]]["status"]=="ok" for t in rows)}
    full=len(complete)==len(g)
    status=Counter(answers[t["id"]]["status"] for t in tasks if t["id"] in answers)
    result={"planned_records":len(tasks),"planned_cases":len(g),"completed_records":sum(status.values()),
            "completed_cases":len(complete),"complete_valid_cases":len(valid),"record_statuses":dict(status),
            "information_only":{k:policy_values(g,fn) for k,fn in INFO_METRICS.items()},
            "all_attempted_cases":{},"complete_valid_cases_only":{}}
    for k in OUTPUT_METRICS:
        fn=lambda t:observed_score(t,answers.get(t["id"]),k)
        result["all_attempted_cases"][k]=policy_values(complete,fn,bootstrap and full)
        result["complete_valid_cases_only"][k]=policy_values(valid,fn,False)
    return result

def summarize(out,manifest,tasks,attempts,terminal):
    totals=Counter()
    by_type={}
    ids={t["id"]:t for t in tasks}
    with_usage=0
    for a in attempts:
        use=a.get("metadata",{}).get("usage",{})
        if use:
            totals.update(use);with_usage+=1
            by_type.setdefault(ids[a["id"]]["record_type"],Counter()).update(use)
    report={"run_id":manifest["run_id"],"source":manifest["source"],"model":manifest["model"],
            "settings":manifest["settings"],"dataset":manifest["dataset"],"scheduled":len(tasks),
            "completed":len(terminal),"remaining":len(tasks)-len(terminal),
            "attempt_statuses":dict(Counter(a["status"] for a in attempts)),
            "complete_valid":len(terminal)==len(tasks) and all(a["status"]=="ok" for a in terminal.values()),
            "api_usage":{"attempts_logged":len(attempts),"attempts_with_usage":with_usage,
                         "reported_token_totals":dict(totals),"raw_totals_by_record_type":{k:dict(v) for k,v in by_type.items()},
                         "observed_model_versions":sorted({a.get("metadata",{}).get("model_version") for a in attempts}-{None}),
                         "note":"Provider-reported usage only; unequal numbers of scar/non-scar records overall by stratum. Compare weighted policy means, not raw totals."},
            "selection":metrics(tasks,terminal,True),
            "by_initial_residual_count":{str(c):metrics([t for t in tasks if t["initial_residual_count"]==c],terminal) for c in (1,2,3)},
            "by_update":{u:metrics([t for t in tasks if t["update_type"]==u],terminal) for u in UPDATES},
            "limitations":manifest["limitations"],
            "note":"Primary contrast selection.all_attempted_cases.oracle_exact.contrasts.scar_minus_random; strata by residual count are essential. Positive means selecting a scar helps; negative means it hurts."}
    if attempts and attempts[-1]["status"]=="error": report["last_error"]=attempts[-1]["error"]
    write_json(out/"report.json",report)
    return report


def run(out,model="gemini-3.5-flash",budget=8192,max_new=12,timeout=300,report_only=False,dry_run=False,client=None,progress=True):
    if budget<=0 or max_new<0 or timeout<=0: raise ValueError("Invalid settings")
    tasks,dataset=read_tasks()
    out=Path(out)
    ordered=schedule(tasks)
    if dry_run:
        return {"dry_run":True,"scheduled":len(tasks),"first_batch":[t["id"] for t in ordered[:max_new or len(tasks)]],
                "first_prompt":ordered[0]["prompt"]}
    mp=out/"run.json"
    if report_only:
        m=json.loads(mp.read_text(encoding="utf-8"))
        if m["protocol"]!=PROTOCOL or m["dataset"]!=dataset or m["run_id"]!=sha({k:v for k,v in m.items() if k!="run_id"})[:24]:
            raise ValueError("Run manifest mismatch")
        attempts,terminal,_=load_ledger(out,m,tasks)
        return summarize(out,m,tasks,attempts,terminal)
    source="injected_test_client" if client is not None else SOURCE
    client=client or Gemini(timeout)
    m=manifest_for(dataset,model,budget,client,source)
    out.mkdir(parents=True,exist_ok=True)
    if mp.exists():
        if json.loads(mp.read_text(encoding="utf-8"))!=m: raise ValueError("Run settings/model/SDK/dataset changed. Use a fresh --out directory.")
    else:
        if any(out.iterdir()): raise ValueError("Use a new empty --out directory")
        write_json(mp,m)
    attempts,terminal,versions=load_ledger(out,m,tasks)
    pending=[t for t in ordered if t["id"] not in terminal]
    for t in pending[:max_new or len(pending)]:
        if progress: print(f"[{len(terminal)+1}/{len(tasks)}] {t['id']}",flush=True)
        seed=int(sha(t["case_id"])[:8],16)%2147483647
        start=time.monotonic()
        row={"run_id":m["run_id"],"id":t["id"],"seed":seed,"started_at_utc":datetime.now(timezone.utc).isoformat()}
        try:
            g=client.generate(model,t["prompt"],m["settings"],seed)
            row["metadata"]=g["metadata"]
            v=row["metadata"].get("model_version")
            reason,text=g["done_reason"],g["response_text"]
            row.update(text=text,done_reason=reason)
            if v and versions and v not in versions:
                raise GeminiError("API model version changed; start a separate run directory")
            if v: versions.add(v)
            row["status"]="truncated" if reason=="length" else "ok" if reason=="stop" and parse(text) is not None else "unusable"
        except GeminiError as exc:
            row.update(status="error",error=str(exc))
        row["elapsed_seconds"]=round(time.monotonic()-start,3)
        append_row(out/"answers.jsonl",row)
        attempts.append(row)
        if row["status"]=="error":
            if progress: print(row["error"],file=sys.stderr,flush=True)
            break
        terminal[t["id"]]=row
    return summarize(out,m,tasks,attempts,terminal)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="gemini-3.5-flash")
    p.add_argument("--out",default="psc-selection-8192")
    p.add_argument("--num-predict",type=int,default=8192)
    p.add_argument("--max-new",type=int,default=12,help="New calls; 0 = all remaining")
    p.add_argument("--timeout",type=float,default=300)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--report-only",action="store_true")
    mode.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    try:
        r=run(a.out,a.model,a.num_predict,a.max_new,a.timeout,a.report_only,a.dry_run)
    except (ValueError,OSError,KeyError,RuntimeError) as exc:
        print(str(exc),file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Saved responses remain. Resume with the same settings.",file=sys.stderr)
        return 130
    if a.dry_run:
        print(json.dumps(r,ensure_ascii=False,indent=2))
        return 0
    print(json.dumps({k:r[k] for k in ("run_id","scheduled","completed","remaining","attempt_statuses","api_usage","complete_valid")},ensure_ascii=False,indent=2))
    print("Report:",Path(a.out)/"report.json")
    return 2 if r.get("last_error") else 0
if __name__=="__main__":
    raise SystemExit(main())
