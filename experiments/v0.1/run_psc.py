"""Run the PSC-AI observable memory experiment through Gemini Developer API."""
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
from psc_benchmark import ARMS, UPDATES, FIELDS, sha, read_tasks, schedule
from gemini_adapter import Gemini, GeminiError

SOURCE = "google_gemini_api_public_response"
PROTOCOL = "psc-ai-gemini-run-v0.1"
LIMITATIONS = [
    "Synthetic signed binary graph analogue; not a test of biological cognition, consciousness, or actual sheaf cohomology.",
    "Memory representations are externally constructed; independent API calls do not measure intrinsic memory, spontaneous scar formation, or internal latent bottlenecks.",
    "Arms differ in amount and content of retained evidence; no equal-token or equal-information control. Scar selection is fixed before the update. Re-expansion is externally supplied, not model retrieval.",
    "Evidence-gold uses all full networks consistent with displayed records, without hidden archive selection assumptions. Oracle-gold uses the original full network. UNKNOWN can be correct on the evidence but not the oracle.",
    "Single authorized update per case. Related tasks within the same graph family are not independent.",
    "No hidden reasoning text collected. API-reported token counts are not a measure of internal reasoning quality.",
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
                    "generation_seed":"sha256(case_id), same across matched arms; best effort",
                    "schedule_seed":17,"stateful_chat":False},
        "limitations":LIMITATIONS}
    m["run_id"]=sha(m)[:24]
    return m

def ratio(correct,n):
    return {"correct":correct,"n":n,"rate":correct/n if n else None}

def metrics(tasks,answers):
    rows=[]
    invalid=Counter()
    for t in tasks:
        a=answers.get(t["id"])
        if a is None: continue
        if a["status"]!="ok":
            invalid[a["status"]]+=1
            continue
        o=parse(a["text"])
        if o is None: raise ValueError("Invalid answer in ledger")
        rows.append((t,o))
    n=len(rows)
    result={"planned":len(tasks),"completed":n+sum(invalid.values()),"valid":n,"unusable":dict(invalid)}
    result["evidence_accuracy"]={k:ratio(sum(o[k]==t["gold"][k] for t,o in rows),n) for k in FIELDS}
    result["oracle_accuracy"]={k:ratio(sum(o[k]==t["oracle"][k] for t,o in rows),n) for k in FIELDS}
    result["evidence_exact"]=ratio(sum(o==t["gold"] for t,o in rows),n)
    result["oracle_exact"]=ratio(sum(o==t["oracle"] for t,o in rows),n)
    result["evidence_exact_all_completed"]=ratio(result["evidence_exact"]["correct"],result["completed"])
    result["oracle_exact_all_completed"]=ratio(result["oracle_exact"]["correct"],result["completed"])
    result["information_ceiling"]={k:ratio(sum(t["gold"][k]!="UNKNOWN" for t in tasks),len(tasks)) for k in FIELDS}
    result["information_ceiling"]["all_fields"]=ratio(sum(all(v!="UNKNOWN" for v in t["gold"].values()) for t in tasks),len(tasks))
    unknown=[(t,o,k) for t,o in rows for k in FIELDS if t["gold"][k]=="UNKNOWN"]
    known=[(t,o,k) for t,o in rows for k in FIELDS if t["gold"][k]!="UNKNOWN"]
    result["justified_unknown"]=ratio(sum(o[k]=="UNKNOWN" for t,o,k in unknown),len(unknown))
    result["unsupported_certainty"]=ratio(sum(o[k]!="UNKNOWN" for t,o,k in unknown),len(unknown))
    result["unnecessary_unknown"]=ratio(sum(o[k]=="UNKNOWN" for t,o,k in known),len(known))
    actual_unsat=[(t,o) for t,o in rows if t["oracle"]["current"]=="UNSAT"]
    warranted_unsat=[(t,o) for t,o in rows if t["gold"]["current"]=="UNSAT"]
    result["false_resolution_oracle"]=ratio(sum(o["current"]=="SAT" for t,o in actual_unsat),len(actual_unsat))
    result["false_resolution_evidence"]=ratio(sum(o["current"]=="SAT" for t,o in warranted_unsat),len(warranted_unsat))
    result["continuation_on_oracle_unsat"]=ratio(sum(o["independent"]==t["oracle"]["independent"] for t,o in actual_unsat),len(actual_unsat))
    result["continuation_on_evidence_unsat"]=ratio(sum(o["independent"]==t["oracle"]["independent"] for t,o in warranted_unsat),len(warranted_unsat))
    result["confusion"]={k:dict(Counter(t["gold"][k]+" -> "+o[k] for t,o in rows)) for k in FIELDS}
    result["possible_worlds_mean"]=sum(t["possible_worlds"] for t in tasks)/len(tasks) if tasks else None
    return result

def paired(tasks,answers):
    grouped={}
    for t in tasks: grouped.setdefault(t["case_id"],{})[t["arm"]]=t
    def score(t,o,metric):
        if metric=="evidence_exact": return int(o==t["gold"])
        if metric=="oracle_exact": return int(o==t["oracle"])
        if metric=="current_oracle": return int(o["current"]==t["oracle"]["current"])
        raise ValueError(metric)
    result={}
    for low,high in zip(ARMS,ARMS[1:]):
        comparisons={}
        for metric in ("evidence_exact","oracle_exact","current_oracle"):
            fam={}
            for case,arms in grouped.items():
                l,h=arms[low],arms[high]
                la,ha=answers.get(l["id"]),answers.get(h["id"])
                if not la or not ha or la["status"]!="ok" or ha["status"]!="ok": continue
                diff=score(h,parse(ha["text"]),metric)-score(l,parse(la["text"]),metric)
                fam.setdefault(l["family_id"],[]).append(diff)
            diffs=[d for ds in fam.values() for d in ds]
            complete=len(diffs)==len(grouped)
            ci=None
            # Only compute cluster uncertainty for the complete balanced design.
            if complete:
                means=[sum(ds)/len(ds) for ds in fam.values()]
                rng=random.Random(17)
                draws=sorted(sum(rng.choices(means,k=len(means)))/len(means) for _ in range(2000))
                ci=[draws[50],draws[1949]]
            comparisons[metric]={"high_minus_low":sum(diffs)/len(diffs) if diffs else None,
                "matched_cases":len(diffs),"families":len(fam),"wins":sum(d>0 for d in diffs),
                "losses":sum(d<0 for d in diffs),"ties":sum(d==0 for d in diffs),
                "cluster_bootstrap95":ci,"complete":complete}
        result[high+"_minus_"+low]=comparisons
    return result

def summarize(out,manifest,tasks,attempts,terminal):
    totals=Counter()
    by_arm={a:Counter() for a in ARMS}
    ids={t["id"]:t for t in tasks}
    with_usage=0
    for r in attempts:
        usage=r.get("metadata",{}).get("usage",{})
        if usage:
            totals.update(usage)
            by_arm[ids[r["id"]]["arm"]].update(usage)
            with_usage+=1
    report={"run_id":manifest["run_id"],"source":manifest["source"],"model":manifest["model"],
            "settings":manifest["settings"],"dataset":manifest["dataset"],"scheduled":len(tasks),
            "completed":len(terminal),"remaining":len(tasks)-len(terminal),
            "attempt_statuses":dict(Counter(r["status"] for r in attempts)),
            "complete_valid":len(terminal)==len(tasks) and all(r["status"]=="ok" for r in terminal.values()),
            "api_usage":{"attempts_logged":len(attempts),"attempts_with_usage":with_usage,
                         "reported_token_totals":dict(totals),"reported_tokens_by_arm":{a:dict(v) for a,v in by_arm.items()},
                         "observed_model_versions":sorted({r.get("metadata",{}).get("model_version") for r in attempts}-{None}),
                         "note":"Provider-reported usage only; errors and interrupted requests may incur charges."},
            "arms":{a:metrics([t for t in tasks if t["arm"]==a],terminal) for a in ARMS},
            "by_update":{u:{a:metrics([t for t in tasks if t["arm"]==a and t["update_type"]==u],terminal)
                             for a in ARMS} for u in UPDATES},
            "by_initial_residual_count":{str(c):{a:metrics([t for t in tasks if t["arm"]==a and t["initial_residual_count"]==c],terminal)
                                          for a in ARMS} for c in range(4)},
            "paired_adjacent_arms":paired(tasks,terminal),"limitations":manifest["limitations"],
            "note":"Partial/invalid runs are descriptive. Compare evidence and oracle separately; an oracle failure may be warranted UNKNOWN."}
    if attempts and attempts[-1]["status"]=="error": report["last_error"]=attempts[-1]["error"]
    write_json(out/"report.json",report)
    return report

def run(out,model="gemini-3.5-flash",budget=2048,max_new=20,timeout=300,report_only=False,dry_run=False,client=None,progress=True):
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
    p.add_argument("--out",default="psc-gemini-flash")
    p.add_argument("--num-predict",type=int,default=2048)
    p.add_argument("--max-new",type=int,default=20,help="New calls; 0 = all remaining")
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
