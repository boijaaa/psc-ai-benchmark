"""PSC-AI v0.4 paired temporal overwrite revision diagnostic."""
from __future__ import annotations
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("absent", "reaffirm", "changed")
VARIANTS = ("neutral", "temporal_guard")
UPDATES = ("independent_flip", "subset_chords_update", "all_chords_update", "tree_flip")
FIELDS = {
    "prior": ("SAT", "UNSAT", "UNKNOWN"),
    "current": ("SAT", "UNSAT", "UNKNOWN"),
    "transition": ("STABLE_SAT", "REPAIRED", "PERSISTENT", "INTRODUCED", "UNKNOWN"),
    "old_relation": ("SAME", "DIFF", "UNKNOWN"),
    "independent": ("0", "1", "UNKNOWN"),
}
SEED = 26122304
N_FAMILIES = 12
N_TASKS = N_FAMILIES * len(MODES)**2 * len(VARIANTS)
PROTOCOL = "psc-ai-api-temporal-v0.4"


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

GUARD = ("Temporal audit: the archive records facts at the INITIAL time, not current values. "
         "An edge being listed in an authorized update does not delete its initial-time evidence, even if its relation changes. "
         "Choose which single old record best supports reconstructing the initial network and later states from it. "
         "Do not confuse revising the current network with discarding historical evidence.")

def worlds(f,edge):
    mem={"known":{e:f["values"][e] for e in f["tree"]+[f["independent_edge"],edge]},
         "count":len(f["mismatch"])}
    return len(list(possible_assignments(f,mem)))

def updates_for(f,retained,retrieved,fillers,old_mode,new_mode):
    # Always exactly two authorized writes. All candidate old relations are
    # displayed, so the new relation can be recognized as changed/reaffirmed.
    # Hidden fillers are held fixed (tree parity), with a precommitted order.
    upd={}
    for e,mode in ((retained,old_mode),(retrieved,new_mode)):
        if mode!="absent":
            upd[e]=f["values"][e]^(mode=="changed")
    for e in fillers[:2-len(upd)]:
        upd[e]=forest_prediction(f,e)
    return {e:int(v) for e,v in upd.items()}

def build():
    tasks=[]
    # 6 families for k=1 and 6 for k=3. The minority observation is unique
    # and sufficient for reconstructing ALL initial relations.
    for i in range(18):
        if i%3==1: continue
        f=generate_family(i)
        count=len(f["mismatch"])
        rare=[e for e in f["chords"] if (e in f["mismatch"])==(count==1)]
        assert len(rare)==1
        retained=rare[0]
        rng=random.Random(SEED+100000+i)
        retrieved=rng.choice(sorted(set(f["chords"])-{retained}))
        fillers=sorted(set(f["chords"])-{retained,retrieved})
        rng.shuffle(fillers)
        assert worlds(f,retained)==1 and worlds(f,retrieved)==3
        for old_mode,new_mode in itertools.product(MODES,repeat=2):
            upd=updates_for(f,retained,retrieved,fillers,old_mode,new_mode)
            neutral,allowed=revise_prompt(f,retained,retrieved,upd)
            assert set(allowed)=={retained,retrieved}
            for variant in VARIANTS:
                prompt=neutral if variant=="neutral" else neutral.replace("INITIAL NETWORK (topology and retained tree):",GUARD+"\nINITIAL NETWORK (topology and retained tree):",1)
                tasks.append({"id":f"{f['family_id']}/{old_mode}/{new_mode}/{variant}",
                              "family_id":f["family_id"],"initial_residual_count":count,
                              "retained_mode":old_mode,"retrieved_mode":new_mode,"variant":variant,
                              "retained_edge":retained,"retrieved_edge":retrieved,"allowed":allowed,
                              "worlds_if_retained":1,"worlds_if_retrieved":3,
                              "retained_old_value":f["values"][retained],"retrieved_old_value":f["values"][retrieved],
                              "updates":upd,"family":f,"prompt":prompt})
    assert len(tasks)==N_TASKS
    return tasks

def write_dataset(directory=HERE):
    tasks=build()
    raw="".join(canonical(t)+"\n" for t in tasks).encode("utf-8")
    (Path(directory)/"tasks.jsonl").write_bytes(raw)
    man={"protocol":PROTOCOL,"sha256":hashlib.sha256(raw).hexdigest(),"questions":N_TASKS,
         "families":N_FAMILIES,"initial_residual_counts":[1,3],"retained_update_modes":list(MODES),
         "retrieved_update_modes":list(MODES),"variants":list(VARIANTS),"seed":SEED,
         "records_per_revision":2,"archive_budget":1,"authorized_updates_per_case":2}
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
    groups=Counter((t["family_id"],t["retained_mode"],t["retrieved_mode"],t["variant"]) for t in tasks)
    if len(groups)!=N_TASKS or set(groups.values())!={1} or len({t["family_id"] for t in tasks})!=N_FAMILIES:
        raise ValueError("Invalid factorial design")
    return tasks,man

def schedule(tasks):
    rng=random.Random(17)
    groups={}
    for t in tasks: groups.setdefault(t["family_id"],[]).append(t)
    q=[]
    for c in (3,1):
        ids=sorted(f for f,rows in groups.items() if rows[0]["initial_residual_count"]==c)
        rng.shuffle(ids);q.append(ids)
    out=[]
    for pair in zip(*q):
        for f in pair:
            rows=list(groups[f]);rng.shuffle(rows);out.extend(rows)
    return out

if __name__=="__main__":
    print(json.dumps(write_dataset(),indent=2))
