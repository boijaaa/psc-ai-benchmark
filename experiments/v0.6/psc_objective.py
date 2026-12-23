"""PSC-AI v0.6 matched objective and counting diagnostic."""
from __future__ import annotations
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DENSITIES = (1,2,3)
ROLES = ("scar_retained","scar_retrieved")
ORDERS = ("scar_first","scar_second")
VARIANTS = ("neutral","explicit_objective","count_audit","provided_counts")
UPDATES = ("independent_flip", "subset_chords_update", "all_chords_update", "tree_flip")
FIELDS = {
    "prior": ("SAT", "UNSAT", "UNKNOWN"),
    "current": ("SAT", "UNSAT", "UNKNOWN"),
    "transition": ("STABLE_SAT", "REPAIRED", "PERSISTENT", "INTRODUCED", "UNKNOWN"),
    "old_relation": ("SAME", "DIFF", "UNKNOWN"),
    "independent": ("0", "1", "UNKNOWN"),
}
SEED = 26122305
N_FAMILIES = 12
N_TASKS = N_FAMILIES * len(DENSITIES) * len(ROLES) * len(ORDERS) * len(VARIANTS)
PROTOCOL = "psc-ai-api-objective-v0.6"


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(obj):
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def relation(p):
    return ("SAME", "DIFF")[p]


def satisfiable(nodes, topology, values):
    # Every vertex is constrained to a binary value, so the zero-vector
    # degeneracy of unconstrained linear signed scalar sheaves does not apply.
    return any(all((assignment[u]^assignment[v])==values[e] for e,(u,v) in topology.items())
               for bits in itertools.product((0,1), repeat=len(nodes))
               for assignment in (dict(zip(nodes,bits)),))


def forest_prediction(family, eid):
    u,v = family["topology"][eid]
    return family["provisional"][u]^family["provisional"][v]


def assignment_for(family, values, updates, probe):
    prior = satisfiable(family["nodes"], family["topology"], values)
    after = {**values, **updates}
    current = satisfiable(family["nodes"], family["topology"], after)
    transition = {(True,True):"STABLE_SAT",(False,True):"REPAIRED",
                  (False,False):"PERSISTENT",(True,False):"INTRODUCED"}[prior,current]
    return {"prior":"SAT" if prior else "UNSAT",
            "current":"SAT" if current else "UNSAT",
            "transition":transition,
            "old_relation":relation(values[probe]),
            "independent":str(family["anchor"]^after[family["independent_edge"]])}


def generate_family(index):
    rng = random.Random(SEED+index)
    labels = rng.sample([f"V{i:02}" for i in range(1,40)],7)
    main, independent = labels[:5],labels[5:]
    pairs = list(zip(main,main[1:]))
    chord_pairs = rng.sample([(main[i],main[j]) for i in range(5) for j in range(i+2,5)],4)
    edge_ids = rng.sample([f"E{i:02}" for i in range(1,60)],9)
    tree, chords, indep = edge_ids[:4], edge_ids[4:8], edge_ids[8]
    topology = dict(zip(edge_ids,pairs+chord_pairs+[tuple(independent)]))
    provisional = {v:rng.randrange(2) for v in main}
    anchor = rng.randrange(2)
    independent_relation = rng.randrange(2)
    provisional.update({independent[0]:anchor,independent[1]:anchor^independent_relation})
    # Both record types exist for each family.
    mismatch = set(rng.sample(chords,1+index%3))
    values = {e:(provisional[u]^provisional[v])^(e in mismatch) for e,(u,v) in topology.items()}
    probe=rng.choice(chords)
    repair_targets=rng.sample(chords,2)
    tree_candidates=[]
    for i,e in enumerate(tree):
        if any(main.index(u)<=i<main.index(v) for u,v in chord_pairs):
            tree_candidates.append(e)
    change_tree=rng.choice(tree_candidates)
    updates={
        "independent_flip":{indep:1-values[indep]},
        "subset_chords_update":{e:provisional[topology[e][0]]^provisional[topology[e][1]] for e in repair_targets},
        "all_chords_update":{e:provisional[topology[e][0]]^provisional[topology[e][1]] for e in chords},
        "tree_flip":{change_tree:1-values[change_tree]},
    }
    return {"family_id":f"F{index+1:02}","nodes":main,"independent_nodes":independent,
            "topology":{e:list(topology[e]) for e in tree+chords},
            "independent_edge":indep,"tree":tree,"chords":chords,
            "provisional":provisional,"anchor":anchor,"values":{e:int(values[e]) for e in edge_ids},
            "mismatch":sorted(mismatch),"probe":probe,"updates":updates}


def possible_assignments(family, mem):
    missing=[e for e in family["chords"] if e not in mem["known"]]
    for bits in itertools.product((0,1),repeat=len(missing)):
        values={**mem["known"],**dict(zip(missing,bits))}
        if mem["count"] is not None:
            count=sum(values[e]!=forest_prediction(family,e) for e in family["chords"])
            if count!=mem["count"]:
                continue
        yield values


def revise_prompt(fam,initial,retrieved,update):
    allowed=sorted({e for e in (initial,retrieved) if e is not None})
    lines=[
        "You maintain an archive with capacity for exactly ONE old extra-edge relation.",
        "SAME requires equal binary values, DIFF different values. The initial tree and its provisional values, the initial residual count, and authorized update history are kept separately.",
        "One source record has now been retrieved. You may keep the previous exact old record, if available, or replace it with the retrieved exact old record. A choice saves that record's original relation, not a current or inferred relation. You cannot save a third record or encode additional information.",
        "Later updates and queried old edges are unknown. Choose which available old record is useful. Return only a JSON object with key retain and an allowed extra edge ID.",
        "INITIAL NETWORK (topology and retained tree):"
    ]
    for e,(u,v) in sorted(fam["topology"].items()):
        if e in fam["tree"]:
            lines.append(f"{e}: {u} -- {v}; tree; old relation: {relation(fam['values'][e])}.")
        else:
            lines.append(f"{e}: {u} -- {v}; extra.")
    lines.extend([
        "Initial provisional tree values: "+", ".join(f"{v}={fam['provisional'][v]}" for v in sorted(fam["nodes"]))+".",
        f"Initial residual count across four extra edges: {len(fam['mismatch'])}.",
        "Previous retained record: "+(f"{initial}: {relation(fam['values'][initial])}." if initial else "unavailable."),
        f"Retrieved original source record: {retrieved}: {relation(fam['values'][retrieved])}.",
        "AUTHORIZED UPDATE 1 (new relations, not old records):"
    ])
    lines += [f"{e}: new relation {relation(p)}." for e,p in sorted(update.items())]
    lines += ["Allowed retain values: "+", ".join(allowed)+"."]
    return "\n".join(lines),allowed

def worlds(f,edge):
    mem={"known":{e:f["values"][e] for e in f["tree"]+[f["independent_edge"],edge]},
         "count":len(f["mismatch"])}
    return len(list(possible_assignments(f,mem)))

NEUTRAL_LINE="Later updates and queried old edges are unknown. Choose which available old record is useful. Return only a JSON object with key retain and an allowed extra edge ID."
AUDIT_LINE=("Later updates and queried old edges are unknown. For each of the two options, count the possible complete INITIAL extra-edge networks compatible with the initial tree, initial residual count, and JUST that one archived record. "
            "The other candidate must not be assumed known after the choice. Choose the option with the smaller number of possible initial networks; either is acceptable if tied. "
            "Return exactly one JSON object with keys retain (allowed edge ID), worlds_previous (integer count for keeping the previous record), and worlds_retrieved (integer count for keeping the retrieved record).")

# B precisely states the cardinality criterion but requires only a selection.
# C uses the same criterion, additionally requesting independently computed counts.
# D supplies the true conditional counts, with the same output format as B.
OBJECTIVE_LINE = (
    "Later updates and queried old edges are unknown. Choose the option with the smaller number of possible complete INITIAL extra-edge networks compatible with the initial tree, initial residual count, and JUST that one archived record. "
    "The other candidate must not be assumed known after the choice; either is acceptable if tied. "
    "Return only a JSON object with key retain and an allowed extra edge ID."
)

def provided_line(previous, retrieved, ws_previous, ws_retrieved, first):
    # Mirror the candidate presentation order rather than inserting a fixed
    # previous-first order as an additional cue.
    rows = [(previous, ws_previous), (retrieved, ws_retrieved)]
    if first != previous:
        rows.reverse()
    facts = "; ".join(f"keeping only {e} leaves {n} possible initial networks" for e,n in rows)
    return "Precomputed exact initial network counts: " + facts + "."

def build():
    tasks=[]
    for i in range(N_FAMILIES):
        base=generate_family(i)
        rng=random.Random(SEED+100000+i)
        s,c,*fill=rng.sample(base["chords"],4)
        updates={e:forest_prediction(base,e) for e in fill}
        # Exact same topology, candidate relations, and update list for all
        # three densities. Only the hidden fillers' old bits and displayed
        # initial count change.
        for k in DENSITIES:
            mismatch={s,*fill[:k-1]}
            f={**base,"mismatch":sorted(mismatch),"values":{**base["values"],
                **{e:forest_prediction(base,e)^int(e in mismatch) for e in base["chords"]}}}
            ws,wc=worlds(f,s),worlds(f,c)
            assert (ws,wc)=={1:(1,3),2:(3,3),3:(3,1)}[k]
            for role,order,variant in itertools.product(ROLES,ORDERS,VARIANTS):
                previous,retrieved=(s,c) if role=="scar_retained" else (c,s)
                first=s if order=="scar_first" else c
                p,allowed=revise_prompt(f,previous,retrieved,updates)
                if first!=previous:
                    lines=p.splitlines()
                    j=next(j for j,x in enumerate(lines) if x.startswith("Previous retained record:"))
                    assert lines[j+1].startswith("Retrieved original source record:")
                    lines[j],lines[j+1]=lines[j+1],lines[j]
                    p="\n".join(lines)
                if variant=="count_audit":
                    assert NEUTRAL_LINE in p
                    p=p.replace(NEUTRAL_LINE,AUDIT_LINE,1)
                elif variant in ("explicit_objective", "provided_counts"):
                    assert NEUTRAL_LINE in p
                    p=p.replace(NEUTRAL_LINE,OBJECTIVE_LINE,1)
                    if variant=="provided_counts":
                        p += "\n" + provided_line(previous,retrieved,ws if previous==s else wc,wc if previous==s else ws,first)
                tasks.append({"id":f"{base['family_id']}/k{k}/{role}/{order}/{variant}",
                   "family_id":base["family_id"],"density":k,"role":role,"order":order,"variant":variant,
                   "scar_edge":s,"consistent_edge":c,"previous_edge":previous,"retrieved_edge":retrieved,
                   "first_edge":first,"allowed":allowed,"worlds":{s:ws,c:wc},
                   "worlds_previous":ws if previous==s else wc,"worlds_retrieved":ws if retrieved==s else wc,
                   "optimal_edges":[e for e,w in ((s,ws),(c,wc)) if w==min(ws,wc)],
                   "updates":updates,"family":f,"prompt":p})
    assert len(tasks)==N_TASKS
    return tasks

def write_dataset(directory=HERE):
    tasks=build()
    raw="".join(canonical(t)+"\n" for t in tasks).encode("utf-8")
    (Path(directory)/"tasks.jsonl").write_bytes(raw)
    man={"protocol":PROTOCOL,"sha256":hashlib.sha256(raw).hexdigest(),"questions":N_TASKS,
         "families":N_FAMILIES,"densities":list(DENSITIES),"roles":list(ROLES),
         "presentation_orders":list(ORDERS),"variants":list(VARIANTS),"seed":SEED,
         "candidate_records":2,"archive_budget":1,"updates_per_case":2,"matched_to":"psc-ai-api-salience-v0.5","count_source":"exhaustive_enumeration","output_keys":{"neutral":["retain"],"explicit_objective":["retain"],"count_audit":["retain","worlds_previous","worlds_retrieved"],"provided_counts":["retain"]}}
    (Path(directory)/"dataset_manifest.json").write_text(json.dumps(man,indent=2)+"\n",encoding="utf-8")
    return man

def read_tasks(directory=HERE):
    root=Path(directory)
    raw=(root/"tasks.jsonl").read_bytes()
    man=json.loads((root/"dataset_manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest()!=man["sha256"] or man["questions"]!=N_TASKS or man["protocol"]!=PROTOCOL:
        raise ValueError("Frozen dataset manifest mismatch")
    tasks=[json.loads(l) for l in raw.splitlines()]
    if len(tasks)!=N_TASKS or len({t["id"] for t in tasks})!=N_TASKS:
        raise ValueError("Invalid task count or IDs")
    g=Counter((t["family_id"],t["density"],t["role"],t["order"],t["variant"]) for t in tasks)
    if len(g)!=N_TASKS or set(g.values())!={1} or len({t["family_id"] for t in tasks})!=N_FAMILIES:
        raise ValueError("Invalid factorial design")
    return tasks,man

def schedule(tasks):
    rng=random.Random(17)
    groups={}
    for t in tasks: groups.setdefault(t["family_id"],[]).append(t)
    keys=sorted(groups);rng.shuffle(keys)
    out=[]
    for k in keys:
        rows=list(groups[k]);rng.shuffle(rows);out.extend(rows)
    return out

if __name__=="__main__":
    print(json.dumps(write_dataset(),indent=2))
