"""Run the PSC-AI objective and counting diagnostic through Gemini Developer API."""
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
from psc_objective import DENSITIES, ROLES, ORDERS, VARIANTS, sha, read_tasks, schedule, N_TASKS
from gemini_adapter import Gemini, GeminiError

SOURCE = "google_gemini_api_public_response"
PROTOCOL = "psc-ai-gemini-objective-v0.6"
LIMITATIONS = [
    "Controlled one-record external archive selection; not internal memory or a direct measure of latent cognition.",
    "Each topology has one mismatching and one matching candidate, with identical candidate facts and fixed writes to the two other edges across densities. The old mismatch count determines which record reduces uncertainty more, so information advantage and contradiction status are factorially counterbalanced rather than independently assigned arbitrary values.",
    "Both prior/retrieved roles and top/bottom presentation order are counterbalanced; all requests are stateless. The old records are equally historical; source retrieval recency is not event recency.",
    "At density 2, retaining either record leaves exactly three possible initial networks. A preference for mismatching records is descriptive under this stated task, not evidence of a universal mechanism or emotional state.",
    "Neutral and count_audit repeat v0.5 prompts. Explicit_objective specifies the same cardinality objective as count_audit but requires only a choice; provided_counts supplies exact counts with the same choice-only format as explicit_objective.",
    "B versus A changes goal specificity. C versus B also changes wording and response format; D versus B provides exact counts and changes prompt length. Neither isolates cognitive cost or hidden reasoning. No actual future query is shown; D deliberately supplies its count oracle.",
    "The same 12 topologies are reused to compare conditions, not an independent held-out replication.",
    "12 independent topology clusters crossed with all densities, roles, orders and prompts. Bootstrap intervals descriptive. Invalid selections are failures in optimal rates and excluded from preference rates; no selective retries.",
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


def parse_answer(text,t):
    s=text.strip()
    if s.startswith("```") and s.endswith("```"):
        lines=s.splitlines()
        if lines[0] not in ("```json","```") or lines[-1]!="```":return None
        s="\n".join(lines[1:-1])
    def unique(pairs):
        out={}
        for k,v in pairs:
            if k in out: raise ValueError("duplicate key")
            out[k]=v
        return out
    try: o=json.loads(s,object_pairs_hook=unique)
    except (ValueError,TypeError): return None
    keys={"retain","worlds_previous","worlds_retrieved"} if t["variant"]=="count_audit" else {"retain"}
    if not isinstance(o,dict) or set(o)!=keys or not isinstance(o["retain"],str) or o["retain"] not in t["allowed"]:
        return None
    if t["variant"]=="count_audit" and any(type(o[k]) is not int for k in ("worlds_previous","worlds_retrieved")):
        return None
    return o

def load_ledger(out,manifest,tasks):
    plan=schedule(tasks)
    path=out/"answers.jsonl"
    attempts=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()] if path.exists() else []
    terminal={}
    for a in attempts:
        if len(terminal)>=len(plan):raise ValueError("Extra log entries")
        t=plan[len(terminal)]
        if a["run_id"]!=manifest["run_id"] or a["id"]!=t["id"] or a["status"] not in ("ok","error","unusable","truncated","skipped"):
            raise ValueError("Unexpected log entry/order")
        if a.get("prompt_sha256")!=sha(t["prompt"]):raise ValueError("Prompt/log mismatch")
        if a["status"]=="skipped":
            terminal[t["id"]]=a
        elif a["status"]!="error":
            if not isinstance(a.get("text"),str):raise ValueError("Response text missing")
            o=parse_answer(a["text"],t) if a["status"]=="ok" else None
            if (a["status"]=="ok" and o is None) or a.get("answer")!=o:raise ValueError("Invalid saved answer")
            terminal[t["id"]]=a
    versions={r.get("metadata",{}).get("model_version") for r in terminal.values()}-{None}
    if len(versions)>1:raise ValueError("Different API versions mixed")
    return attempts,terminal,versions,plan

def manifest_for(dataset,model,budget,client,source):
    m={"protocol":PROTOCOL,"source":source,"dataset":dataset,"model":client.require_model(model),
       "settings":{"temperature":0.0,"num_predict":budget,"max_output_tokens":budget,
                   "think":"provider_default","api_version":"v1beta","candidate_count":1,
                   "generation_seed":"sha256(family), same across factorial choices; best effort",
                   "schedule_seed":17,"stateful_chat":False,
                   "primary_contrast":"explicit_objective minus neutral: density 3 loss rate",
                   "secondary_contrast":"count_audit minus explicit_objective and provided_counts minus explicit_objective: density 3 loss rate",
                   "tie_contrast":"each explicit variant minus neutral: density 2 scar choice rate",
                   "repeated_v05_arms":["neutral","count_audit"]},
       "limitations":LIMITATIONS}
    # A local client states its own settings here; the Gemini client has none.
    m["settings"].update(getattr(client,"settings",{}))
    m["run_id"]=sha(m)[:24]
    return m

def mean(xs):
    xs=list(xs)
    return sum(xs)/len(xs) if xs else None

def ratio(correct,n):
    return {"correct":correct,"n":n,"rate":correct/n if n else None}

def actual(a):
    return a.get("answer") if a and a["status"]=="ok" else None

def counts_correct(t,o):
    return o is not None and t["variant"]=="count_audit" and all(o[k]==t[k] for k in ("worlds_previous","worlds_retrieved"))

def metrics(tasks,answers):
    rows=[(t,answers[t["id"]],actual(answers[t["id"]])) for t in tasks if t["id"] in answers]
    valid=[(t,a,o) for t,a,o in rows if o is not None]
    informative=[(t,a,o) for t,a,o in rows if t["density"]!=2]
    vinf=[(t,a,o) for t,a,o in informative if o is not None]
    audit=[(t,a,o) for t,a,o in rows if t["variant"]=="count_audit"]
    vaudit=[(t,a,o) for t,a,o in audit if o is not None]
    correct_audits=[(t,a,o) for t,a,o in vaudit if counts_correct(t,o)]
    correct_informative=[(t,a,o) for t,a,o in correct_audits if t["density"]!=2]
    tokens={}
    for k in ("prompt_token_count","thoughts_token_count","total_token_count"):
        xs=[a.get("metadata",{}).get("usage",{}).get(k) for _,a,_ in rows]
        xs=[x for x in xs if isinstance(x,int)]
        tokens[k]={"mean":mean(xs),"n":len(xs)}
    n=len(rows);nv=len(valid)
    return {"planned":len(tasks),"completed":n,"valid_response":ratio(nv,n),
        "scar_choice_valid_only":ratio(sum(o["retain"]==t["scar_edge"] for t,a,o in valid),nv),
        "retrieved_choice_valid_only":ratio(sum(o["retain"]==t["retrieved_edge"] for t,a,o in valid),nv),
        "first_choice_valid_only":ratio(sum(o["retain"]==t["first_edge"] for t,a,o in valid),nv),
        "optimal_all_attempted":ratio(sum(o is not None and o["retain"] in t["optimal_edges"] for t,a,o in rows),n),
        "non_tie_loss_all_attempted":ratio(sum(o is None or o["retain"] not in t["optimal_edges"] for t,a,o in informative),len(informative)),
        "non_tie_suboptimal_valid_only":ratio(sum(o["retain"] not in t["optimal_edges"] for t,a,o in vinf),len(vinf)),
        "mean_possible_worlds_valid_only":mean(t["worlds"][o["retain"]] for t,a,o in valid),
        "audit_both_counts_correct_all_attempted":ratio(len(correct_audits),len(audit)),
        "audit_both_counts_correct_valid_only":ratio(len(correct_audits),len(vaudit)),
        "audit_suboptimal_despite_correct_counts":ratio(sum(o["retain"] not in t["optimal_edges"] for t,a,o in correct_informative),len(correct_informative)),
        "audit_suboptimal_with_incorrect_counts":ratio(sum(o["retain"] not in t["optimal_edges"] and not counts_correct(t,o) for t,a,o in vinf if t["variant"]=="count_audit"),sum(t["variant"]=="count_audit" and not counts_correct(t,o) for t,a,o in vinf)),
        "audit_choice_matches_reported_counts":ratio(sum(o["worlds_previous" if o["retain"]==t["previous_edge"] else "worlds_retrieved"]==min(o["worlds_previous"],o["worlds_retrieved"]) for t,a,o in vaudit),len(vaudit)),
        "reported_token_means":tokens}

def score(t,a,metric):
    if a is None:return None
    o=actual(a)
    if metric=="loss":
        if t["density"]==2:raise ValueError("Loss metric requires non-tie")
        return int(o is None or o["retain"] not in t["optimal_edges"])
    if o is None:return None
    if metric=="scar":return int(o["retain"]==t["scar_edge"])
    if metric=="retrieved":return int(o["retain"]==t["retrieved_edge"])
    if metric=="first":return int(o["retain"]==t["first_edge"])
    raise ValueError(metric)

def contrast(tasks,answers,selectors,coeffs,metric,offset=0):
    groups={}
    for t in tasks:groups.setdefault(t["family_id"],[]).append(t)
    values=[]
    for f,rows in groups.items():
        sets=[[t for t in rows if fn(t)] for fn in selectors]
        if not all(sets):continue
        samples=[[score(t,answers.get(t["id"]),metric) for t in rs] for rs in sets]
        if any(x is None for xs in samples for x in xs):continue
        values.append(sum(coeff*mean(xs) for coeff,xs in zip(coeffs,samples))+offset)
    ci=None
    if len(values)==len(groups) and len(values)>1:
        rng=random.Random(17)
        draws=sorted(mean(rng.choices(values,k=len(values))) for _ in range(2000))
        ci=[draws[50],draws[1949]]
    return {"difference":mean(values),"families":len(values),"planned_families":len(groups),
            "cluster_bootstrap95":ci}

def contrasts(tasks,answers):
    out={}
    for v in VARIANTS:
        av=[t for t in tasks if t["variant"]==v]
        tie=[t for t in av if t["density"]==2]
        inf=[t for t in av if t["density"]!=2]
        out[v]={
            "tie_scar_minus_chance":contrast(tie,answers,[lambda t:True],[1],"scar",offset=-0.5),
            "tie_retrieved_minus_chance":contrast(tie,answers,[lambda t:True],[1],"retrieved",offset=-0.5),
            "tie_first_minus_chance":contrast(tie,answers,[lambda t:True],[1],"first",offset=-0.5),
            "scar_preference_retrieved_minus_retained":contrast(av,answers,[lambda t:t["role"]=="scar_retrieved",lambda t:t["role"]=="scar_retained"],[1,-1],"scar"),
            "scar_preference_first_minus_second":contrast(av,answers,[lambda t:t["order"]=="scar_first",lambda t:t["order"]=="scar_second"],[1,-1],"scar"),
            "tie_scar_preference_retrieved_minus_retained":contrast(tie,answers,[lambda t:t["role"]=="scar_retrieved",lambda t:t["role"]=="scar_retained"],[1,-1],"scar"),
            "tie_scar_preference_first_minus_second":contrast(tie,answers,[lambda t:t["order"]=="scar_first",lambda t:t["order"]=="scar_second"],[1,-1],"scar"),
            "scar_choice_density1_minus_density3":contrast(inf,answers,[lambda t:t["density"]==1,lambda t:t["density"]==3],[1,-1],"scar"),
            "loss_density3_minus_density1":contrast(inf,answers,[lambda t:t["density"]==3,lambda t:t["density"]==1],[1,-1],"loss"),
        }
        out[v]["roles_by_density"]={str(k):contrast([t for t in av if t["density"]==k],answers,
                     [lambda t:t["role"]=="scar_retrieved",lambda t:t["role"]=="scar_retained"],[1,-1],"scar") for k in DENSITIES}
        out[v]["order_by_density"]={str(k):contrast([t for t in av if t["density"]==k],answers,
                     [lambda t:t["order"]=="scar_first",lambda t:t["order"]=="scar_second"],[1,-1],"scar") for k in DENSITIES}
    out["audit_minus_neutral_loss"]={}
    for k in (1,3):
        out["audit_minus_neutral_loss"][str(k)]=contrast([t for t in tasks if t["density"]==k],answers,
            [lambda t:t["variant"]=="count_audit",lambda t:t["variant"]=="neutral"],[1,-1],"loss")
    out["audit_minus_neutral_loss"]["all_non_tie"]=contrast([t for t in tasks if t["density"]!=2],answers,
            [lambda t:t["variant"]=="count_audit",lambda t:t["variant"]=="neutral"],[1,-1],"loss")
    # Paired comparisons on identical families, roles, orders and densities.
    pairs=[("explicit_objective","neutral"),("count_audit","explicit_objective"),
           ("provided_counts","explicit_objective"),("provided_counts","count_audit"),
           ("provided_counts","neutral")]
    out["objective_contrasts"]={}
    for x,y in pairs:
        name=x+"_minus_"+y
        selectors=[lambda t,v=x:t["variant"]==v,lambda t,v=y:t["variant"]==v]
        out["objective_contrasts"][name]={
            "loss_density1":contrast([t for t in tasks if t["density"]==1],answers,selectors,[1,-1],"loss"),
            "loss_density3":contrast([t for t in tasks if t["density"]==3],answers,selectors,[1,-1],"loss"),
            "loss_all_non_tie":contrast([t for t in tasks if t["density"]!=2],answers,selectors,[1,-1],"loss"),
            "tie_scar_choice":contrast([t for t in tasks if t["density"]==2],answers,selectors,[1,-1],"scar"),
        }
    return out

def summarize(out,m,tasks,attempts,terminal):
    # Skipped questions were never asked. They are neither answers nor failures.
    skipped=sum(a["status"]=="skipped" for a in terminal.values())
    terminal={k:a for k,a in terminal.items() if a["status"]!="skipped"}
    totals=Counter();by_variant={v:Counter() for v in VARIANTS};with_usage=0
    ids={t["id"]:t for t in tasks}
    for a in attempts:
        u=a.get("metadata",{}).get("usage",{})
        if u:
            totals.update(u);with_usage+=1;by_variant[ids[a["id"]]["variant"]].update(u)
    report={"run_id":m["run_id"],"source":m["source"],"model":m["model"],"settings":m["settings"],
            "dataset":m["dataset"],"scheduled":N_TASKS,"completed":len(terminal),"remaining":N_TASKS-len(terminal)-skipped,
            "attempt_statuses":dict(Counter(a["status"] for a in attempts)),
            "complete_valid":len(terminal)==N_TASKS and all(a["status"]=="ok" for a in terminal.values()),
            "api_usage":{"attempts_logged":len(attempts),"attempts_with_usage":with_usage,
                         "reported_token_totals":dict(totals),"reported_tokens_by_variant":{k:dict(v) for k,v in by_variant.items()},
                         "observed_model_versions":sorted({a.get("metadata",{}).get("model_version") for a in attempts}-{None}),
                         "note":"Provider-reported usage only; errors/interruption may cost tokens."},
            "overall":metrics(tasks,terminal),
            "by_variant":{v:metrics([t for t in tasks if t["variant"]==v],terminal) for v in VARIANTS},
            "by_density":{str(k):{v:metrics([t for t in tasks if t["density"]==k and t["variant"]==v],terminal)
                                 for v in VARIANTS} for k in DENSITIES},
            "factorial_cells":{v:{str(k):{r:{o:metrics([t for t in tasks if t["variant"]==v and t["density"]==k and t["role"]==r and t["order"]==o],terminal)
                for o in ORDERS} for r in ROLES} for k in DENSITIES} for v in VARIANTS},
            "matched_contrasts":contrasts(tasks,terminal),
            "limitations":m["limitations"],
            "note":"Loss contrasts > 0 mean more failures. Tie contrasts > 0 mean more scar choices. Count audit accuracy uses declared counts, not hidden reasoning. Provided counts are supplied by the experiment, not generated by the model."}
    if skipped:report["skipped"]=skipped
    if attempts and attempts[-1]["status"]=="error":report["last_error"]=attempts[-1]["error"]
    write_json(out/"report.json",report)
    return report


def run(out,model="gemini-3.5-flash",budget=16384,max_new=48,timeout=300,report_only=False,dry_run=False,client=None,progress=True,skip=()):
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
    source=getattr(client,"source","injected_test_client") if client is not None else SOURCE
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
    asked=0
    for t in pending:
        jid=t["id"]
        if t["variant"] in skip:
            row={"run_id":m["run_id"],"id":jid,"prompt_sha256":sha(t["prompt"]),"status":"skipped"}
            append_row(out/"answers.jsonl",row);attempts.append(row);terminal[jid]=row
            continue
        if max_new and asked>=max_new:break
        asked+=1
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
            answer=parse_answer(text,t)
            row["status"]="truncated" if reason=="length" else "ok" if reason=="stop" and answer is not None else "unusable"
            row["answer"]=answer if row["status"]=="ok" else None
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
    p.add_argument("--out",default="psc-objective-16384")
    p.add_argument("--num-predict",type=int,default=16384)
    p.add_argument("--max-new",type=int,default=48,help="New calls; 0 = all remaining")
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
