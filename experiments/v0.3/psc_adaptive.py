"""PSC-AI v0.3 bounded explicit memory selection and revision."""
from __future__ import annotations
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICIES = ("model_adaptive", "model_frozen", "random_adaptive", "rarity_adaptive", "scar_adaptive", "consistent_adaptive")
UPDATES = ("independent_flip", "subset_chords_update", "all_chords_update", "tree_flip")
FIELDS = {
    "prior": ("SAT", "UNSAT", "UNKNOWN"),
    "current": ("SAT", "UNSAT", "UNKNOWN"),
    "transition": ("STABLE_SAT", "REPAIRED", "PERSISTENT", "INTRODUCED", "UNKNOWN"),
    "old_relation": ("SAME", "DIFF", "UNKNOWN"),
    "independent": ("0", "1", "UNKNOWN"),
}
SEED = 26122303
N_FAMILIES = 18
N_STAGES = 3
N_TASKS = N_FAMILIES * (2 + N_STAGES * 4)
PROTOCOL = "psc-ai-api-adaptive-v0.3"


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


def prompt_text(family, mem, updates):
    indep=family["independent_edge"]
    topology={**family["topology"],indep:family["independent_nodes"]}
    lines=[
        "You are auditing an archived network of binary switches. Each node has value 0 or 1.",
        "An edge marked SAME requires its endpoint values to be equal; DIFF requires them to differ.",
        "The previous network contains exactly the listed edges. Exactly one old extra-edge relation is archived; the other three relations are omitted. No edges are omitted.",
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



def encode_prompt(fam):
    lines=[
        "You are designing a one-record archive for an initially observed binary switch network.",
        "SAME requires equal binary values, DIFF different binary values. A tree's provisional values need not satisfy every extra edge.",
        "After this call the original full extra-edge records will be discarded. All later calls retain the tree, the initial residual count, and exactly ONE chosen old extra-edge relation. Later updates may overwrite relations; queries may ask about old values or whether all current constraints can be satisfied. You do not know any later update or queried edge.",
        "Choose one of the four extra edges to preserve useful exact evidence for these unknown future queries. The machine will save its original relation. Do not encode other information. Return only one JSON object with key retain, whose value is the chosen extra edge ID.",
        "INITIAL NETWORK:"
    ]
    for e,(u,v) in sorted(fam["topology"].items()):
        lines.append(f"{e}: {u} -- {v}; {'tree' if e in fam['tree'] else 'extra'}; old relation: {relation(fam['values'][e])}.")
    lines += ["Initial provisional tree values: "+", ".join(f"{v}={fam['provisional'][v]}" for v in sorted(fam["nodes"]))+".",
              f"Initial residual count across four extra edges: {len(fam['mismatch'])}.",
              "The independent component has separately retained exact records and is outside this memory choice.",
              "Allowed retain values: "+", ".join(sorted(fam["chords"]))+"."]
    return "\n".join(lines)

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

def eval_prompt(fam,mem,history,probe):
    # Reuse the explicit evidence rules, replacing the single update with the
    # ordered public history. No evaluator answers are passed to memory writes.
    effective={e:p for upd in history for e,p in upd.items()}
    p=prompt_text({**fam,"probe":probe},mem,effective)
    start=p.index("AUTHORIZED UPDATE (")
    end=p.index("\n\nReturn exactly",start)
    lines=["AUTHORIZED UPDATE HISTORY (in order; later replacements override earlier ones; all other relations persist):"]
    for i,upd in enumerate(history,1):
        lines.append(f"Update {i}:")
        lines.extend(f"{e}: new relation {relation(v)}." for e,v in sorted(upd.items()))
    p=p[:start]+"\n".join(lines)+p[end:]
    p=p.replace("main network BEFORE the update","initial main network BEFORE ANY update")
    p=p.replace("main network AFTER the update","main network AFTER ALL listed updates")
    p=p.replace("BEFORE the update.","BEFORE ANY update.").replace("AFTER the update.","AFTER ALL listed updates.")
    p=p.replace("UNKNOWN if both possibilities remain.","UNKNOWN if both possibilities remain. Transition is from the initial network to the final network after all listed updates.")
    return p

def build():
    out=[]
    for i in range(N_FAMILIES):
        f=generate_family(i)
        rng=random.Random(SEED+100000+i)
        retrieve=rng.choice(f["chords"])
        # Precommit three separate probes, independent of choices and update contents.
        probes=rng.sample(f["chords"],3)
        first=f["updates"]["subset_chords_update"]
        second={**f["updates"]["tree_flip"],**f["updates"]["independent_flip"]}
        # Third update: set two old extra edges to their parity under the
        # updated tree; may leave other contradictions intact.
        effective={**f["values"],**first,**second}
        tree_vals={f["nodes"][0]:0}
        for e in f["tree"]:
            u,v=f["topology"][e]
            tree_vals[v]=tree_vals[u]^effective[e]
        targets=rng.sample(f["chords"],2)
        third={e:tree_vals[f["topology"][e][0]]^tree_vals[f["topology"][e][1]] for e in targets}
        history=[first,second,third]
        stages=[]
        for stage in (1,2,3):
            updates={e:v for upd in history[:stage] for e,v in upd.items()}
            probe=probes[stage-1]
            oracle=assignment_for(f,f["values"],updates,probe)
            records=[]
            for edge in sorted(f["chords"]):
                mem={"known":{e:f["values"][e] for e in f["tree"]+[f["independent_edge"],edge]},
                     "count":len(f["mismatch"])}
                worlds=list(possible_assignments(f,mem))
                assert f["values"] in worlds
                poss=[assignment_for(f,v,updates,probe) for v in worlds]
                gold={k:poss[0][k] if all(p[k]==poss[0][k] for p in poss) else "UNKNOWN" for k in FIELDS}
                records.append({"id":f"{f['family_id']}/s{stage}/{edge}","stage":stage,
                    "record_edge":edge,"gold":gold,"oracle":oracle,"possible_worlds":len(worlds),
                    "prompt":eval_prompt(f,mem,history[:stage],probe)})
            stages.append({"stage":stage,"probe":probe,"records":records})
        out.append({"family_id":f["family_id"],"initial_residual_count":len(f["mismatch"]),
                    "family":f,"retrieve":retrieve,"history":history,"stages":stages,
                    "encode_prompt":encode_prompt(f)})
    return out

def write_dataset(directory=HERE):
    families=build()
    raw="".join(canonical(t)+"\n" for t in families).encode("utf-8")
    (Path(directory)/"families.jsonl").write_bytes(raw)
    manifest={"protocol":PROTOCOL,"sha256":hashlib.sha256(raw).hexdigest(),
              "questions":N_TASKS,"families":N_FAMILIES,"stages":3,"record_choices_per_stage":4,
              "initial_residual_counts":[1,2,3],"policies":list(POLICIES),"seed":SEED,
              "selection_calls_per_family":2,"evaluation_calls_per_family":12}
    (Path(directory)/"dataset_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return manifest

def read_families(directory=HERE):
    root=Path(directory)
    raw=(root/"families.jsonl").read_bytes()
    man=json.loads((root/"dataset_manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest()!=man["sha256"] or man["questions"]!=N_TASKS or man["protocol"]!=PROTOCOL:
        raise ValueError("Frozen dataset manifest mismatch")
    families=[json.loads(l) for l in raw.splitlines()]
    if len(families)!=N_FAMILIES or len({f["family_id"] for f in families})!=N_FAMILIES:
        raise ValueError("Invalid family count")
    return families,man

def schedule(families):
    rng=random.Random(17)
    queues=[]
    for c in (2,3,1):
        rows=sorted((f for f in families if f["initial_residual_count"]==c),key=lambda f:f["family_id"])
        rng.shuffle(rows);queues.append(rows)
    return [f for group in zip(*queues) for f in group]

def execution_ids(item):
    f=item["family_id"]
    stages=[]
    for s in item["stages"]:
        ids=[t["id"] for t in s["records"]]
        random.Random(int(sha([17,f,s["stage"]])[:8],16)).shuffle(ids)
        stages.append(ids)
    return [f+"/encode"]+stages[0]+[f+"/revise"]+stages[1]+stages[2]

if __name__=="__main__":
    print(json.dumps(write_dataset(),indent=2))
