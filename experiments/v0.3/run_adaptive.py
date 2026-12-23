"""Run the PSC-AI adaptive one-slot memory experiment through Gemini Developer API."""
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
from psc_adaptive import POLICIES, FIELDS, sha, read_families, schedule, execution_ids, revise_prompt, N_TASKS, possible_assignments
from gemini_adapter import Gemini, GeminiError

SOURCE = "google_gemini_api_public_response"
PROTOCOL = "psc-ai-gemini-adaptive-v0.3"
LIMITATIONS = [
    "An external one-slot archive, not the model's intrinsic memory. Each call is stateless. The machine supplies the exact old relation of the selected edge and does not allow free-text memory.",
    "Selection is made before unknown updates/probes. Revision sees only the chosen old record, one precommitted retrieved old record, and update 1. Later evaluations receive the selected old record and common public update history, not earlier answers or the discarded original records.",
    "The original mismatch count, tree and public update history are separately retained at equal capacity across policies. This is a restricted memory-slot budget, not a bound on total context or underlying latent memory.",
    "All four possible evaluation records are called once per stage. Counterfactual baseline scores and model-path scores share these responses; they are not independent arms. No evaluator answer or oracle is sent to the selector.",
    "Invalid selections produce no validated record for scoring; revision may recover from a failed encoding using the retrieved record. Invalid evaluations are failures in accuracy. No selective retries.",
    "18 graph families, three related stages. Family-level bootstrap intervals are descriptive. Baselines average uniform choices within each preference set; actual model makes one choice per selection call.",
    "Same fact count does not imply identical information value; provider-reported tokens are not internal compute. This does not test biological cognition or consciousness.",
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

def make_job(item,jid,terminal):
    fid=item["family_id"]
    if jid==fid+"/encode":
        return {"id":jid,"kind":"encode","prompt":item["encode_prompt"],"allowed":sorted(item["family"]["chords"])}
    if jid==fid+"/revise":
        initial=terminal[fid+"/encode"].get("retained")
        prompt,allowed=revise_prompt(item["family"],initial,item["retrieve"],item["history"][0])
        return {"id":jid,"kind":"revise","prompt":prompt,"allowed":allowed}
    for s in item["stages"]:
        for t in s["records"]:
            if t["id"]==jid:
                return {"id":jid,"kind":"evaluate","prompt":t["prompt"],"stage":t["stage"]}
    raise ValueError("Unknown job")

def load_ledger(out,manifest,families):
    plan=[(f,jid) for f in schedule(families) for jid in execution_ids(f)]
    path=out/"answers.jsonl"
    attempts=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()] if path.exists() else []
    terminal={}
    for r in attempts:
        if len(terminal)>=len(plan): raise ValueError("Extra log entries")
        item,jid=plan[len(terminal)]
        if r["run_id"]!=manifest["run_id"] or r["id"]!=jid or r["status"] not in ("ok","error","unusable","truncated"):
            raise ValueError("Unexpected log entry/order")
        job=make_job(item,jid,terminal)
        if r.get("prompt_sha256")!=sha(job["prompt"]) or r.get("kind")!=job["kind"]: raise ValueError("Prompt/log mismatch")
        if r["status"]!="error":
            if not isinstance(r.get("text"),str): raise ValueError("Response text missing")
            if job["kind"]=="evaluate":
                if r["status"]=="ok" and parse(r["text"]) is None: raise ValueError("Invalid saved evaluation")
            else:
                selected=parse_choice(r["text"],job["allowed"]) if r["status"]=="ok" else None
                if (r["status"]=="ok" and selected is None) or r.get("retained")!=selected:
                    raise ValueError("Invalid saved memory choice")
            terminal[jid]=r
    versions={r.get("metadata",{}).get("model_version") for r in terminal.values()}-{None}
    if len(versions)>1: raise ValueError("Different API versions mixed")
    return attempts,terminal,versions,plan

def manifest_for(dataset,model,budget,client,source):
    m={"protocol":PROTOCOL,"source":source,"dataset":dataset,"model":client.require_model(model),
       "settings":{"temperature":0.0,"num_predict":budget,"max_output_tokens":budget,
                   "think":"provider_default","api_version":"v1beta","candidate_count":1,
                   "generation_seed":"sha256(family and stage), same across record choices; best effort",
                   "schedule_seed":17,"stateful_chat":False,"primary_metric":"oracle_exact",
                   "archive_budget_records":1},
       "limitations":LIMITATIONS}
    m["run_id"]=sha(m)[:24]
    return m

def mean(xs):
    xs=list(xs)
    return sum(xs)/len(xs) if xs else None

def uniform(edges):
    edges=sorted(set(edges))
    return {e:1/len(edges) for e in edges}

def preference(item,edges,rule):
    f=item["family"]
    edges=list(set(edges))
    if rule=="random": return uniform(edges)
    if rule=="scar":
        return uniform([e for e in edges if e in f["mismatch"]] or edges)
    if rule=="consistent":
        return uniform([e for e in edges if e not in f["mismatch"]] or edges)
    # Minimize the number of possible initial networks after retaining one record.
    # Count is known; no future query or update is used. The candidate itself
    # is known during selection, as is the retained tree.
    counts={}
    for e in edges:
        mem={"known":{x:f["values"][x] for x in f["tree"]+[f["independent_edge"],e]},
             "count":len(f["mismatch"])}
        counts[e]=len(list(possible_assignments(f,mem)))
    return uniform([e for e in edges if counts[e]==min(counts.values())])

def distributions(item,answers):
    fid=item["family_id"]
    initial=answers[fid+"/encode"].get("retained")
    revised=answers[fid+"/revise"].get("retained")
    dist={"model_adaptive":[{initial:1},{revised:1},{revised:1}],
          "model_frozen":[{initial:1}]*3}
    for p in POLICIES[2:]:
        rule=p.removesuffix("_adaptive")
        first=preference(item,item["family"]["chords"],rule)
        after={}
        for e,w in first.items():
            for q,v in preference(item,{e,item["retrieve"]},rule).items():
                after[q]=after.get(q,0)+w*v
        dist[p]=[first,after,after]
    return dist

METRICS=("oracle_exact","evidence_exact","information_determinate","current_oracle","old_relation_oracle",
         "independent_correct","valid_response","evaluation_thoughts_tokens","evaluation_total_tokens",
         "unsupported_certainty_any")

def score_record(t,a,metric):
    if t is None: return None if metric in ("evaluation_thoughts_tokens","evaluation_total_tokens","unsupported_certainty_any") else 0
    if metric=="information_determinate": return int(all(v!="UNKNOWN" for v in t["gold"].values()))
    if metric=="valid_response": return int(a["status"]=="ok")
    if metric in ("evaluation_thoughts_tokens","evaluation_total_tokens"):
        k={"evaluation_thoughts_tokens":"thoughts_token_count","evaluation_total_tokens":"total_token_count"}[metric]
        return a.get("metadata",{}).get("usage",{}).get(k)
    if a["status"]!="ok":
        return None if metric=="unsupported_certainty_any" else 0
    o=parse(a["text"])
    if metric=="oracle_exact": return int(o==t["oracle"])
    if metric=="evidence_exact": return int(o==t["gold"])
    if metric=="unsupported_certainty_any": return int(any(t["gold"][k]=="UNKNOWN" and o[k]!="UNKNOWN" for k in FIELDS))
    k={"current_oracle":"current","old_relation_oracle":"old_relation","independent_correct":"independent"}[metric]
    return int(o[k]==t["oracle"][k])

def family_scores(item,answers):
    d=distributions(item,answers)
    results=[]
    for i,s in enumerate(item["stages"]):
        rec={t["record_edge"]:t for t in s["records"]}
        result={}
        for p in POLICIES:
            result[p]={}
            for m in METRICS:
                values=[]
                for e,w in d[p][i].items():
                    t=rec.get(e)
                    v=score_record(t,answers[t["id"]] if t else None,m)
                    values.append((v,w))
                result[p][m]=None if any(v is None for v,_ in values) else sum(v*w for v,w in values)
        results.append(result)
    return results

def summary_scores(rows,stage=None,bootstrap=False):
    # Each family is one cluster; the stage-mean is the unit for contrasts.
    result={}
    for m in METRICS:
        family=[]
        for rs in rows:
            selected=rs if stage is None else [rs[stage-1]]
            vals={}
            for p in POLICIES:
                xs=[r[p][m] for r in selected]
                vals[p]=mean(xs) if all(v is not None for v in xs) else None
            family.append(vals)
        result[m]={"policy_mean":{p:mean(f[p] for f in family if f[p] is not None) for p in POLICIES},
                   "families_by_policy":{p:sum(f[p] is not None for f in family) for p in POLICIES},"contrasts":{}}
        for p in POLICIES[1:]:
            ds=[f["model_adaptive"]-f[p] for f in family if f["model_adaptive"] is not None and f[p] is not None]
            ci=None
            if bootstrap and len(ds)==len(rows) and len(ds)>1:
                rng=random.Random(17)
                draws=sorted(mean(rng.choices(ds,k=len(ds))) for _ in range(2000))
                ci=[draws[50],draws[1949]]
            result[m]["contrasts"]["model_adaptive_minus_"+p]={"difference":mean(ds),"families":len(ds),"cluster_bootstrap95":ci}
    return result

def selection_details(items,answers):
    details=[]
    for item in items:
        fid=item["family_id"]
        first=answers[fid+"/encode"].get("retained")
        after=answers[fid+"/revise"].get("retained")
        rare=set(preference(item,item["family"]["chords"],"rarity"))
        details.append({"family_id":fid,"initial_residual_count":item["initial_residual_count"],
                        "initial_record":first,"retrieved_record":item["retrieve"],"revised_record":after,
                        "initial_record_type":None if first is None else "scar" if first in item["family"]["mismatch"] else "consistent",
                        "initial_rarity_optimal":None if first is None else first in rare,
                        "revised_rarity_optimal_among_available":None if after is None else after in preference(item,{e for e in (first,item["retrieve"]) if e is not None},"rarity"),
                        "changed":first is not None and after is not None and first!=after,
                        "had_alternative":first is not None and first!=item["retrieve"]})
    return {"families":len(details),"valid_initial":sum(d["initial_record"] is not None for d in details),
            "valid_revision":sum(d["revised_record"] is not None for d in details),
            "initial_rarity_optimal":sum(d["initial_rarity_optimal"] is True for d in details),
            "initial_scar":sum(d["initial_record_type"]=="scar" for d in details),
            "initial_consistent":sum(d["initial_record_type"]=="consistent" for d in details),
            "revision_opportunities":sum(d["had_alternative"] for d in details),
            "changed":sum(d["changed"] for d in details),"revised_rarity_optimal_among_available":sum(d["revised_rarity_optimal_among_available"] is True for d in details),
            "details":details}

def summarize(out,m,families,attempts,terminal):
    complete=[f for f in families if all(j in terminal for j in execution_ids(f))]
    rows=[family_scores(f,terminal) for f in complete]
    full=len(complete)==len(families)
    counts=Counter(a["status"] for a in attempts)
    totals=Counter()
    by_kind={}
    with_usage=0
    for a in attempts:
        u=a.get("metadata",{}).get("usage",{})
        if u:
            totals.update(u);with_usage+=1
            by_kind.setdefault(a["kind"],Counter()).update(u)
    report={"run_id":m["run_id"],"source":m["source"],"model":m["model"],"settings":m["settings"],
            "dataset":m["dataset"],"scheduled":N_TASKS,"completed":len(terminal),"remaining":N_TASKS-len(terminal),
            "completed_families":len(complete),"attempt_statuses":dict(counts),
            "complete_valid":full and all(a["status"]=="ok" for a in terminal.values()),
            "api_usage":{"attempts_logged":len(attempts),"attempts_with_usage":with_usage,
                         "reported_token_totals":dict(totals),"reported_token_totals_by_kind":{k:dict(v) for k,v in by_kind.items()},
                         "observed_model_versions":sorted({a.get("metadata",{}).get("model_version") for a in attempts}-{None}),
                         "note":"Policy evaluation costs exclude encoding/revision overhead, reported separately by kind. API usage includes counterfactual record evaluations."},
            "selection":selection_details(complete,terminal),
            "all_stages":summary_scores(rows,bootstrap=full),
            "by_stage":{str(s):summary_scores(rows,stage=s) for s in (1,2,3)},
            "by_initial_residual_count":{},
            "limitations":m["limitations"],
            "note":"Accuracy uses complete families and treats invalid selection/evaluation as failure. Tokens and unsupported certainty use available family observations. The model-frozen counterfactual is the same initial record without revision."}
    for c in (1,2,3):
        subset=[(f,r) for f,r in zip(complete,rows) if f["initial_residual_count"]==c]
        fs=[f for f,_ in subset]; rs=[r for _,r in subset]
        report["by_initial_residual_count"][str(c)]={"selection":selection_details(fs,terminal),
                "all_stages":summary_scores(rs),"by_stage":{str(s):summary_scores(rs,stage=s) for s in (1,2,3)}}
    if attempts and attempts[-1]["status"]=="error": report["last_error"]=attempts[-1]["error"]
    write_json(out/"report.json",report)
    return report

def run(out,model="gemini-3.5-flash",budget=16384,max_new=14,timeout=300,report_only=False,dry_run=False,client=None,progress=True):
    if budget<=0 or max_new<0 or timeout<=0: raise ValueError("Invalid settings")
    families,dataset=read_families();out=Path(out)
    if dry_run:
        order=[j for f in schedule(families) for j in execution_ids(f)]
        return {"dry_run":True,"scheduled":N_TASKS,"first_batch":order[:max_new or N_TASKS],"first_prompt":schedule(families)[0]["encode_prompt"]}
    mp=out/"run.json"
    if report_only:
        m=json.loads(mp.read_text(encoding="utf-8"))
        if m["protocol"]!=PROTOCOL or m["dataset"]!=dataset or m["run_id"]!=sha({k:v for k,v in m.items() if k!="run_id"})[:24]:
            raise ValueError("Run manifest mismatch")
        attempts,terminal,_,_=load_ledger(out,m,families)
        return summarize(out,m,families,attempts,terminal)
    source="injected_test_client" if client is not None else SOURCE
    client=client or Gemini(timeout)
    m=manifest_for(dataset,model,budget,client,source)
    out.mkdir(parents=True,exist_ok=True)
    if mp.exists():
        if json.loads(mp.read_text(encoding="utf-8"))!=m: raise ValueError("Run settings/model/SDK/dataset changed. Use a fresh --out directory.")
    else:
        if any(out.iterdir()): raise ValueError("Use a new empty --out directory")
        write_json(mp,m)
    attempts,terminal,versions,plan=load_ledger(out,m,families)
    pending=plan[len(terminal):]
    for item,jid in pending[:max_new or len(pending)]:
        job=make_job(item,jid,terminal)
        if progress: print(f"[{len(terminal)+1}/{N_TASKS}] {jid}",flush=True)
        seed=int(sha([item["family_id"],job.get("stage",job["kind"])])[:8],16)%2147483647
        start=time.monotonic()
        row={"run_id":m["run_id"],"id":jid,"kind":job["kind"],"seed":seed,"prompt_sha256":sha(job["prompt"]),
             "started_at_utc":datetime.now(timezone.utc).isoformat()}
        try:
            g=client.generate(model,job["prompt"],m["settings"],seed)
            row["metadata"]=g["metadata"]
            v=row["metadata"].get("model_version")
            reason,text=g["done_reason"],g["response_text"]
            row.update(text=text,done_reason=reason)
            if v and versions and v not in versions: raise GeminiError("API model version changed; start a separate run directory")
            if v: versions.add(v)
            answer=parse(text) if job["kind"]=="evaluate" else parse_choice(text,job["allowed"])
            row["status"]="truncated" if reason=="length" else "ok" if reason=="stop" and answer is not None else "unusable"
            if job["kind"]!="evaluate": row["retained"]=answer if row["status"]=="ok" else None
        except GeminiError as exc:
            row.update(status="error",error=str(exc))
        row["elapsed_seconds"]=round(time.monotonic()-start,3)
        append_row(out/"answers.jsonl",row);attempts.append(row)
        if row["status"]=="error":
            if progress: print(row["error"],file=sys.stderr,flush=True)
            break
        terminal[jid]=row
    return summarize(out,m,families,attempts,terminal)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="gemini-3.5-flash")
    p.add_argument("--out",default="psc-adaptive-16384")
    p.add_argument("--num-predict",type=int,default=16384)
    p.add_argument("--max-new",type=int,default=14,help="New calls; 0 = all remaining")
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
    print(json.dumps({k:r[k] for k in ("run_id","scheduled","completed","remaining","completed_families","attempt_statuses","api_usage","complete_valid")},ensure_ascii=False,indent=2))
    print("Report:",Path(a.out)/"report.json")
    return 2 if r.get("last_error") else 0

if __name__=="__main__": raise SystemExit(main())
