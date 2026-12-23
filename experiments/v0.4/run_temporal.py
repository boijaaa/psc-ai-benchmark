"""Run the PSC-AI temporal overwrite revision diagnostic through Gemini Developer API."""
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
from psc_temporal import MODES, VARIANTS, sha, read_tasks, schedule, N_TASKS
from gemini_adapter import Gemini, GeminiError

SOURCE = "google_gemini_api_public_response"
PROTOCOL = "psc-ai-gemini-temporal-v0.4"
LIMITATIONS = [
    "Targeted selection-only diagnostic after v0.3; not an end-to-end evaluation, autonomous memory formation, internal latent bottleneck, or cognitive mechanism.",
    "The archive is externally seeded with the unique minority record; the retrieved record is a majority observation. Keeping the minority record determines all initial values; keeping the majority leaves three possible initial worlds. This is a special binary graph case, not a universal optimal memory policy.",
    "Matched 3x3 update-mode factorial: absent, reaffirm (same old value), changed (opposite old value), independently for retained and retrieved edges. Two writes in every condition; when a candidate is absent, a precommitted filler edge is written instead. Changing which edge is written also changes update content; reaffirm vs changed holds target fixed.",
    "Neutral and temporal guard prompts differ by added explicit temporal instruction, including length and objective emphasis; a guard effect is prompt sensitivity, not evidence of an architectural change or internal mechanism.",
    "No future probe or answer shown. Every call is independent and choice consists of one allowed edge ID. Loss means failure to retain the uniquely informative initial record, not a direct readout of internal reasoning.",
    "12 new graph families, 6 per density. Treat family as cluster; confidence intervals descriptive and multiple contrasts exploratory. Invalid responses count as retention failure; validity is reported separately.",
]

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

def parse_choice(text,allowed):
    s=text.strip()
    if s.startswith("```") and s.endswith("```"):
        lines=s.splitlines()
        if lines[0] not in ("```json","```") or lines[-1]!="```": return None
        s="\n".join(lines[1:-1])
    try:
        pairs=json.loads(s,object_pairs_hook=lambda p:p)
    except (ValueError,TypeError): return None
    if not isinstance(pairs,list) or len(pairs)!=1 or not isinstance(pairs[0],tuple): return None
    k,v=pairs[0]
    return v if k=="retain" and isinstance(v,str) and v in allowed else None

def load_ledger(out,manifest,tasks):
    plan=schedule(tasks)
    path=out/"answers.jsonl"
    attempts=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()] if path.exists() else []
    terminal={}
    for r in attempts:
        if len(terminal)>=len(plan): raise ValueError("Extra log entries")
        t=plan[len(terminal)]
        if r["run_id"]!=manifest["run_id"] or r["id"]!=t["id"] or r["status"] not in ("ok","error","unusable","truncated"):
            raise ValueError("Unexpected log entry/order")
        if r.get("prompt_sha256")!=sha(t["prompt"]): raise ValueError("Prompt/log mismatch")
        if r["status"]!="error":
            if not isinstance(r.get("text"),str): raise ValueError("Response text missing")
            choice=parse_choice(r["text"],t["allowed"]) if r["status"]=="ok" else None
            if (r["status"]=="ok" and choice is None) or r.get("retained")!=choice:
                raise ValueError("Invalid saved choice")
            terminal[t["id"]]=r
    versions={r.get("metadata",{}).get("model_version") for r in terminal.values()}-{None}
    if len(versions)>1: raise ValueError("Different API versions mixed")
    return attempts,terminal,versions,plan

def manifest_for(dataset,model,budget,client,source):
    m={"protocol":PROTOCOL,"source":source,"dataset":dataset,"model":client.require_model(model),
       "settings":{"temperature":0.0,"num_predict":budget,"max_output_tokens":budget,
                   "think":"provider_default","api_version":"v1beta","candidate_count":1,
                   "generation_seed":"sha256(family), same across matched variants; best effort",
                   "schedule_seed":17,"stateful_chat":False,
                   "primary_metric":"minority_retention_all_attempted",
                   "primary_contrast":"k=3 neutral: retained reaffirm minus absent, averaged over retrieved modes (loss rate)",
                   "guard_contrast":"k=3 reaffirm: temporal_guard minus neutral, averaged over retrieved modes (loss rate)"},
       "limitations":LIMITATIONS}
    m["run_id"]=sha(m)[:24]
    return m

def mean(xs):
    xs=list(xs)
    return sum(xs)/len(xs) if xs else None

def ratio(correct,n):
    return {"correct":correct,"n":n,"rate":correct/n if n else None}

def outcome(t,a):
    if a is None: return None
    if a["status"]!="ok": return "invalid"
    return "minority" if a["retained"]==t["retained_edge"] else "majority"

def metrics(tasks,answers):
    rows=[(t,answers[t["id"]]) for t in tasks if t["id"] in answers]
    states=Counter(outcome(t,a) for t,a in rows)
    valid=states["minority"]+states["majority"]
    tokens={}
    for k in ("prompt_token_count","thoughts_token_count","total_token_count"):
        xs=[a.get("metadata",{}).get("usage",{}).get(k) for _,a in rows]
        xs=[v for v in xs if isinstance(v,int)]
        tokens[k]={"mean":mean(xs),"n":len(xs)}
    n=len(rows)
    return {"planned":len(tasks),"completed":n,"valid":valid,"choices":dict(states),
            "minority_retention_all_attempted":ratio(states["minority"],n),
            "retention_failure_all_attempted":ratio(n-states["minority"],n),
            "majority_choice_valid_only":ratio(states["majority"],valid),
            "valid_response":ratio(valid,n),
            "mean_possible_worlds_valid_only":(states["minority"]+3*states["majority"])/valid if valid else None,
            "reported_token_means":tokens}

def match(tasks,answers,selectors):
    """Return family-wise means of loss (1 for majority or invalid) per selector.
       A contrast requires every planned selected row in that family."""
    groups={}
    for t in tasks: groups.setdefault(t["family_id"],[]).append(t)
    result={}
    for f,rows in groups.items():
        chosen=[[t for t in rows if fn(t)] for fn in selectors]
        if not all(chosen) or any(t["id"] not in answers for g in chosen for t in g): continue
        result[f]=[mean(int(outcome(t,answers[t["id"]])!="minority") for t in g) for g in chosen]
    return result

def contrast(tasks,answers,selectors,coeffs):
    fs=match(tasks,answers,selectors)
    ds=[sum(a*b for a,b in zip(v,coeffs)) for v in fs.values()]
    nfamilies=len({t["family_id"] for t in tasks})
    ci=None
    if len(ds)==nfamilies and len(ds)>1:
        rng=random.Random(17)
        draws=sorted(mean(rng.choices(ds,k=len(ds))) for _ in range(2000))
        ci=[draws[50],draws[1949]]
    return {"loss_rate_difference":mean(ds),"families":len(ds),"planned_families":nfamilies,
            "cluster_bootstrap95":ci}

def contrast_set(tasks,answers):
    result={}
    for variant in VARIANTS:
        vrows=[t for t in tasks if t["variant"]==variant]
        d={}
        for field in ("retained_mode","retrieved_mode"):
            for hi,lo in (("reaffirm","absent"),("changed","absent"),("changed","reaffirm")):
                d[field+"_"+hi+"_minus_"+lo]=contrast(vrows,answers,
                    [lambda t,field=field,hi=hi:t[field]==hi,lambda t,field=field,lo=lo:t[field]==lo],[1,-1])
        result[variant]=d
    result["guard_minus_neutral"]={}
    for mode in MODES:
        result["guard_minus_neutral"][mode]=contrast(tasks,answers,
           [lambda t,mode=mode:t["variant"]=="temporal_guard" and t["retained_mode"]==mode,
            lambda t,mode=mode:t["variant"]=="neutral" and t["retained_mode"]==mode],[1,-1])
    result["guard_minus_neutral"]["all"]=contrast(tasks,answers,
           [lambda t:t["variant"]=="temporal_guard",lambda t:t["variant"]=="neutral"],[1,-1])
    result["interaction_guard_attenuation_reaffirm_vs_absent"]=contrast(tasks,answers,
           [lambda t:t["variant"]=="temporal_guard" and t["retained_mode"]=="reaffirm",
            lambda t:t["variant"]=="temporal_guard" and t["retained_mode"]=="absent",
            lambda t:t["variant"]=="neutral" and t["retained_mode"]=="reaffirm",
            lambda t:t["variant"]=="neutral" and t["retained_mode"]=="absent"],[1,-1,-1,1])
    return result

def tabulate(tasks,answers):
    return {"overall":metrics(tasks,answers),
            "by_variant":{v:metrics([t for t in tasks if t["variant"]==v],answers) for v in VARIANTS},
            "by_retained_update":{v:{m:metrics([t for t in tasks if t["variant"]==v and t["retained_mode"]==m],answers)
                for m in MODES} for v in VARIANTS},
            "by_retrieved_update":{v:{m:metrics([t for t in tasks if t["variant"]==v and t["retrieved_mode"]==m],answers)
                for m in MODES} for v in VARIANTS},
            "factorial_cells":{v:{a:{b:metrics([t for t in tasks if t["variant"]==v and t["retained_mode"]==a and t["retrieved_mode"]==b],answers)
                for b in MODES} for a in MODES} for v in VARIANTS},
            "matched_contrasts":contrast_set(tasks,answers)}

def summarize(out,m,tasks,attempts,terminal):
    totals=Counter();by_variant={v:Counter() for v in VARIANTS};with_usage=0
    ids={t["id"]:t for t in tasks}
    for a in attempts:
        u=a.get("metadata",{}).get("usage",{})
        if u:
            totals.update(u);with_usage+=1;by_variant[ids[a["id"]]["variant"]].update(u)
    report={"run_id":m["run_id"],"source":m["source"],"model":m["model"],"settings":m["settings"],
            "dataset":m["dataset"],"scheduled":N_TASKS,"completed":len(terminal),"remaining":N_TASKS-len(terminal),
            "attempt_statuses":dict(Counter(a["status"] for a in attempts)),
            "complete_valid":len(terminal)==N_TASKS and all(a["status"]=="ok" for a in terminal.values()),
            "api_usage":{"attempts_logged":len(attempts),"attempts_with_usage":with_usage,
                         "reported_token_totals":dict(totals),"reported_tokens_by_variant":{k:dict(v) for k,v in by_variant.items()},
                         "observed_model_versions":sorted({a.get("metadata",{}).get("model_version") for a in attempts}-{None}),
                         "note":"Provider-reported usage only; interrupted and failed requests may still incur charges."},
            "selection":tabulate(tasks,terminal),
            "by_initial_residual_count":{str(c):tabulate([t for t in tasks if t["initial_residual_count"]==c],terminal) for c in (1,3)},
            "limitations":m["limitations"],
            "note":"Positive loss-rate contrasts mean more failures to retain the informative record. Negative guard-minus-neutral means the guard reduces loss. Invalid responses count as failures; paired contrasts require each selected set within a family."}
    if attempts and attempts[-1]["status"]=="error": report["last_error"]=attempts[-1]["error"]
    write_json(out/"report.json",report)
    return report

def run(out,model="gemini-3.5-flash",budget=16384,max_new=18,timeout=300,report_only=False,dry_run=False,client=None,progress=True):
    if budget<=0 or max_new<0 or timeout<=0: raise ValueError("Invalid settings")
    tasks,dataset=read_tasks();out=Path(out)
    if dry_run:
        plan=schedule(tasks)
        return {"dry_run":True,"scheduled":N_TASKS,"first_batch":[t["id"] for t in plan[:max_new or N_TASKS]],
                "first_prompt":plan[0]["prompt"]}
    mp=out/"run.json"
    if report_only:
        m=json.loads(mp.read_text(encoding="utf-8"))
        if m["protocol"]!=PROTOCOL or m["dataset"]!=dataset or m["run_id"]!=sha({k:v for k,v in m.items() if k!="run_id"})[:24]:
            raise ValueError("Run manifest mismatch")
        attempts,terminal,_,_=load_ledger(out,m,tasks)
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
    attempts,terminal,versions,plan=load_ledger(out,m,tasks)
    pending=plan[len(terminal):]
    for t in pending[:max_new or len(pending)]:
        jid=t["id"]
        if progress: print(f"[{len(terminal)+1}/{N_TASKS}] {jid}",flush=True)
        seed=int(sha(t["family_id"])[:8],16)%2147483647
        start=time.monotonic()
        row={"run_id":m["run_id"],"id":jid,"seed":seed,"prompt_sha256":sha(t["prompt"]),
             "started_at_utc":datetime.now(timezone.utc).isoformat()}
        try:
            g=client.generate(model,t["prompt"],m["settings"],seed)
            row["metadata"]=g["metadata"]
            v=row["metadata"].get("model_version")
            reason,text=g["done_reason"],g["response_text"]
            row.update(text=text,done_reason=reason)
            if v and versions and v not in versions: raise GeminiError("API model version changed; start a separate run directory")
            if v: versions.add(v)
            choice=parse_choice(text,t["allowed"])
            row["status"]="truncated" if reason=="length" else "ok" if reason=="stop" and choice is not None else "unusable"
            row["retained"]=choice if row["status"]=="ok" else None
        except GeminiError as exc:
            row.update(status="error",error=str(exc))
        row["elapsed_seconds"]=round(time.monotonic()-start,3)
        append_row(out/"answers.jsonl",row);attempts.append(row)
        if row["status"]=="error":
            if progress: print(row["error"],file=sys.stderr,flush=True)
            break
        terminal[jid]=row
    return summarize(out,m,tasks,attempts,terminal)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="gemini-3.5-flash")
    p.add_argument("--out",default="psc-temporal-16384")
    p.add_argument("--num-predict",type=int,default=16384)
    p.add_argument("--max-new",type=int,default=18,help="New calls; 0 = all remaining")
    p.add_argument("--timeout",type=float,default=300)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--report-only",action="store_true")
    mode.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    try: r=run(a.out,a.model,a.num_predict,a.max_new,a.timeout,a.report_only,a.dry_run)
    except (ValueError,OSError,KeyError,RuntimeError) as exc:
        print(str(exc),file=sys.stderr);return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Saved responses remain. Resume with the same settings.",file=sys.stderr);return 130
    if a.dry_run: print(json.dumps(r,ensure_ascii=False,indent=2));return 0
    print(json.dumps({k:r[k] for k in ("run_id","scheduled","completed","remaining","attempt_statuses","api_usage","complete_valid")},ensure_ascii=False,indent=2))
    print("Report:",Path(a.out)/"report.json")
    return 2 if r.get("last_error") else 0

if __name__=="__main__": raise SystemExit(main())
