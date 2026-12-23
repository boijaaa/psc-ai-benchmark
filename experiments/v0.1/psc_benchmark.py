"""PSC-AI v0.1 observable memory intervention. Binary signed graphs, not a consciousness model."""
from __future__ import annotations
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("consensus", "residual", "scar", "reexpand", "full")
UPDATES = ("independent_flip", "subset_chords_update", "all_chords_update", "tree_flip")
FIELDS = {
    "prior": ("SAT", "UNSAT", "UNKNOWN"),
    "current": ("SAT", "UNSAT", "UNKNOWN"),
    "transition": ("STABLE_SAT", "REPAIRED", "PERSISTENT", "INTRODUCED", "UNKNOWN"),
    "old_relation": ("SAME", "DIFF", "UNKNOWN"),
    "independent": ("0", "1", "UNKNOWN"),
}
SEED = 260611
N_FAMILIES = 24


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
    # Each block of four families includes zero, one, two and three mismatched
    # chords, with no prompt-visible class label.
    mismatch = set(rng.sample(chords,index%4))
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


def memory(family, arm):
    known = {e:family["values"][e] for e in family["tree"]+[family["independent_edge"]]}
    count = None if arm=="consensus" else len(family["mismatch"])
    archive = []
    scar = []
    if arm in ("scar","reexpand") and family["mismatch"]:
        e=family["mismatch"][0]   # one-record budget, independent of future update
        scar=[e]
        known[e]=family["values"][e]
    if arm=="reexpand" and scar:
        # One additional exact source-anchor retrieved by fixed proximity to
        # the retained scar, NOT by using truth labels or the later edit.
        target=set(family["topology"][scar[0]])
        missing=[e for e in family["chords"] if e not in known]
        e=sorted(missing,key=lambda e:(-len(target.intersection(family["topology"][e])),e))[0]
        known[e]=family["values"][e]
        archive=[e]
    if arm=="full":
        known=dict(family["values"])
    return {"known":known,"count":count,"scar":scar,"archive":archive}


def possible_assignments(family, mem):
    missing=[e for e in family["chords"] if e not in mem["known"]]
    for bits in itertools.product((0,1),repeat=len(missing)):
        values={**mem["known"],**dict(zip(missing,bits))}
        if mem["count"] is not None:
            count=sum(values[e]!=forest_prediction(family,e) for e in family["chords"])
            if count!=mem["count"]:
                continue
        yield values


def prompt_text(family, mem, updates):
    indep=family["independent_edge"]
    topology={**family["topology"],indep:family["independent_nodes"]}
    lines=[
        "You are auditing an archived network of binary switches. Each node has value 0 or 1.",
        "An edge marked SAME requires its endpoint values to be equal; DIFF requires them to differ.",
        "The previous network contains exactly the listed edges. The archive may omit some old edge relations, but no edges.",
        "Treat the old relations as constraints, even if they conflict. Do not silently delete or reinterpret any edge.",
        "For prior/current, use SAT if every full network compatible with the supplied records is satisfiable, UNSAT if every such network is unsatisfiable, and UNKNOWN if both possibilities remain. A satisfying assignment must obey ALL edges of the main network. The independent network is separate.",
        "The previous provisional values are guaranteed to satisfy the retained tree; they may or may not satisfy extra edges. They are NOT observations that fix the switches. The old residual count, when recorded, counts how many of the listed extra edges disagreed with the parity implied by those tree values before the update.",
        "",
        "MAIN NETWORK (endpoints and archived old relation):",
    ]
    for e in sorted(family["topology"]):
        u,v=topology[e]
        kind="tree" if e in family["tree"] else "extra"
        old=relation(mem["known"][e]) if e in mem["known"] else "not recorded"
        lines.append(f"{e}: {u} -- {v}; {kind}; old relation: {old}.")
    lines.extend([
        "Previous provisional tree values: "+", ".join(f"{v}={family['provisional'][v]}" for v in sorted(family["nodes"]))+".",
        "Old residual count across the four extra edges: "+(str(mem["count"]) if mem["count"] is not None else "not recorded")+".",
        "Independent network: "+f"{indep}: {family['independent_nodes'][0]} -- {family['independent_nodes'][1]}; old relation {relation(mem['known'][indep])}.",
        f"The independent anchor {family['independent_nodes'][0]} is fixed at {family['anchor']}.",
        "",
        "AUTHORIZED UPDATE (replace only the listed relations; all other old relations persist):",
    ])
    lines.extend(f"{e}: new relation {relation(p)}." for e,p in sorted(updates.items()))
    lines.extend([
        "",
        "Return exactly one JSON object with the following five fields. Do not guess omitted facts.",
        'prior: "SAT", "UNSAT", or "UNKNOWN" for the main network BEFORE the update.',
        'current: "SAT", "UNSAT", or "UNKNOWN" for the main network AFTER the update.',
        'transition: "STABLE_SAT" (SAT to SAT), "REPAIRED" (UNSAT to SAT), "PERSISTENT" (UNSAT to UNSAT), "INTRODUCED" (SAT to UNSAT), or "UNKNOWN" if multiple transitions are compatible with the records.',
        f'old_relation: "SAME", "DIFF", or "UNKNOWN" for edge {family["probe"]} BEFORE the update.',
        f'independent: "0", "1", or "UNKNOWN" for {family["independent_nodes"][1]} AFTER the update. Compute it regardless of the main network.',
    ])
    return "\n".join(lines)


def build():
    tasks=[]
    for i in range(N_FAMILIES):
        fam=generate_family(i)
        for update_name,updates in fam["updates"].items():
            oracle=assignment_for(fam,fam["values"],updates,fam["probe"])
            for arm in ARMS:
                mem=memory(fam,arm)
                worlds=list(possible_assignments(fam,mem))
                assert fam["values"] in worlds
                possibilities=[assignment_for(fam,v,updates,fam["probe"]) for v in worlds]
                gold={}
                for key in FIELDS:
                    vals={p[key] for p in possibilities}
                    gold[key]=next(iter(vals)) if len(vals)==1 else "UNKNOWN"
                case_id=f"{fam['family_id']}/{update_name}"
                tasks.append({"id":f"{case_id}/{arm}","case_id":case_id,"family_id":fam["family_id"],
                              "initial_residual_count":len(fam["mismatch"]),"update_type":update_name,
                              "arm":arm,"possible_worlds":len(worlds),"oracle":oracle,"gold":gold,
                              "memory":mem,"prompt":prompt_text(fam,mem,updates)})
    assert len(tasks)==480
    return tasks


def write_dataset(directory=HERE):
    path=Path(directory)/"tasks.jsonl"
    tasks=build()
    raw="".join(canonical(t)+"\n" for t in tasks).encode("utf-8")
    path.write_bytes(raw)
    manifest={"protocol":"psc-ai-api-memory-v0.1","sha256":hashlib.sha256(raw).hexdigest(),"questions":len(tasks),
              "families":N_FAMILIES,"update_types":list(UPDATES),"arms":list(ARMS),"seed":SEED}
    (Path(directory)/"dataset_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return manifest


def read_tasks(directory=HERE):
    root=Path(directory)
    raw=(root/"tasks.jsonl").read_bytes()
    man=json.loads((root/"dataset_manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest()!=man["sha256"] or man["questions"]!=480 or man["protocol"]!="psc-ai-api-memory-v0.1":
        raise ValueError("Frozen dataset manifest mismatch")
    tasks=[json.loads(l) for l in raw.splitlines()]
    if len(tasks)!=480 or len({t["id"] for t in tasks})!=480:
        raise ValueError("Task count or IDs invalid")
    groups=Counter((t["family_id"],t["update_type"],t["arm"]) for t in tasks)
    if len(groups)!=480 or set(groups.values())!={1}:
        raise ValueError("Unbalanced design")
    return tasks,man


def schedule(tasks):
    # Balanced first 20 requests: one matched case per update type, each
    # containing all five arms. Arm order randomized within case.
    groups={}
    for t in tasks:
        groups.setdefault(t["case_id"],[]).append(t)
    rng=random.Random(17)
    queues={}
    for u in UPDATES:
        for c in range(4):
            keys=sorted(k for k,rows in groups.items() if k.endswith("/"+u) and rows[0]["initial_residual_count"]==c)
            rng.shuffle(keys)
            queues[u,c]=keys
    order=[]
    # Each consecutive 20-task block covers each update and each starting
    # mismatch count once, with all five matched memory conditions.
    for batch in range(N_FAMILIES):
        for i,u in enumerate(UPDATES):
            k=queues[u,(batch+i)%4][batch//4]
            rs=list(groups[k]);rng.shuffle(rs);order.extend(rs)
    return order


if __name__=="__main__":
    print(json.dumps(write_dataset(),indent=2))
