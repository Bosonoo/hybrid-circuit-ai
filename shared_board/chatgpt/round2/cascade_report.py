"""CA1. Recalculate paired tests from every public answer and held-out pulse."""
import argparse
from pathlib import Path
import hashlib
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK, HERE, save_json, load_json
from cascade_data import challenge, PANELS, PAIRS, BATCH
from cascade_fit import feedhash, ORDER, STEPS
from cascade_test import AFTER, WINDOW


def check(x, trial):
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,trial)
    assert x["inputs"]==h.hexdigest()
    gold = trial.y.reshape(-1,2)
    assert np.array_equal(np.array(list(x["gold"]),int).reshape(-1,2),gold)
    assert (gold[:,0]!=gold[:,1]).all() and len(gold)==PAIRS
    raw = {}
    for label,y in x["answer"].items():
        assert set(y)<=set("012") and len(y)==2*PAIRS
        raw[label] = np.array(list(y),int).reshape(-1,2)
    pairs = {k:int((v==gold).all(1).sum()) for k,v in raw.items()}
    pairs["single"] = int((raw["full"]==gold).sum())
    pairs["different"] = int((raw["full"][:,0]!=raw["full"][:,1]).sum())
    if "swap_link" in raw:
        right = (raw["full"]==gold).all(1)
        follows = raw["swap_link"]==gold[:,::-1]
        pairs["donor"] = int(follows.sum())
        pairs["reverse"] = int(follows.all(1).sum())
        pairs["cause"] = int((right & follows.all(1)).sum())
    return pairs,raw


def decision(arm, scores, control, baseline):
    s,l = scores["S"],scores["L"]
    def pass_at(n,target):
        return 100*n >= target*PAIRS
    d = {"S":pass_at(s["full"],80),"L":pass_at(l["full"],70),
         "D":all(pass_at(scores[p]["full"],60) for p in "QIP")}
    d["K"] = d["L"] and pass_at(l["random"]-l["strong"],10)
    d["T"] = pass_at(l["t3"]-l["t0"],10) and pass_at(l["t6"]-l["t3"],-10)
    if arm=="C":
        d["M"] = (d["S"] and pass_at(s["full"]-control["S"]["full"],15)
                  and pass_at(s["full"]-s["clear_link"],20)
                  and s["cause"]*100>=70*s["full"])
        d["G"] = all(pass_at(scores[q]["full"]-baseline[q]["full"],10) for q in "SL")
    return d


def report(export=False,tag="CA1",get=challenge,steps=STEPS):
    folder = HERE/"results"/tag
    runs = {}
    def read(n):
        fn = f"{tag}_{n}_result.json"
        if export:
            save_json(folder/fn,load_json(WORK/fn))
        return load_json(folder/fn)
    lines = [tag+" | Fixed-strength pulse, three seeds. Matched pairs /768. Individual /1536.",
             "S swap facts, L late clue, Q 24 silent, I two distractors, P delayed clue.",
             "Name   S   L   Q   I   P   individual S,L,Q,I,P     L distinct   parameters state"]
    for n in ORDER:
        obj = read(n)
        seed = int(n[1])
        m = obj["meta"]
        assert (m["name"],m["tag"],m["updates"],m["batch"])==(n,tag,steps,BATCH)
        r = obj["measurements"]
        scores = {}
        for p in PANELS:
            s,raw = check(r[p],get(seed,p))
            scores[p] = s
            if p=="S":
                assert s["clear_all"]==0
                if n[0]!="C":
                    assert np.array_equal(raw["full"][:,::-1],raw["swap_node"])
                    assert np.array_equal(raw["clear_node"],raw["clear_all"])
            if p=="L":
                assert (raw["full"]==raw["t3"]).all()
                assert np.array_equal(raw["swap_node"],raw["full"])
                if n[0]=="C":
                    assert np.array_equal(raw["swap_link"],raw["full"])
        runs[n] = (m,scores,r["L"]["sensitivity"])
        lines.append(n+"  "+" ".join("%3d"%scores[k]["full"] for k in PANELS)+"   "+
                     " ".join("%4d"%scores[k]["single"] for k in PANELS)+"    %4d    %6d  %5d"%
                     (scores["L"]["different"],m["total"],m["state"]))
    for seed in "123":
        c,f,g = [runs[k+seed][0] for k in "CFG"]
        assert c["inputs"]==g["inputs"]==f["inputs"]
        assert c["model_parent"]==f["model_parent"]
        assert c["total"]==f["total"] and abs(c["total"]/g["total"]-1)<.02
        assert len({r["model_hash"] for r in (c,f,g)})==3
    lines.extend(["", "S. Clear everything, clear nodes, swap nodes, clear links, swap links,",
                  "donor singles, donor pairs, donor among originally correct / correct. L clear links."])
    for n,(m,score,_) in runs.items():
        a,b = score["S"],score["L"]
        lines.append(n+"  "+" ".join("%4s"%a.get(k,"-") for k in
                     ("clear_all","clear_node","swap_node","clear_link","swap_link","donor","reverse"))
                     +"   %4s / %-3d   %4s"%(a.get("cause","-"),a["full"],b.get("clear_link","-")))
    lines.extend(["","L. Blank ticks "+" ".join(map(str,AFTER))+" | Strongest cut, uniform cut."])
    for n,(_,score,_) in runs.items():
        a = score["L"]
        lines.append(n+" "+" ".join("%4d"%a["t"+str(j)] for j in AFTER)
                     +"  | %4d %4d"%(a["strong"],a["random"]))
    lines.extend(["","Sensitivity. Median and 95th percentile voltage error / initial error.",
                  "First coordinate perturbed by .0001 at last pulse. Blank ticks 1,4,12,32.",
                  "Right column is number of changed choices /1536 at those same times."])
    for n,(_,_,r) in runs.items():
        vals = [r[str(t)] for t in WINDOW]
        lines.append(n+" "+" ".join("%.4g/%.4g"%tuple(v["voltage"][:2]) for v in vals)+
                     "  | "+" ".join(str(round(2*PAIRS*v["changed"][2])) for v in vals))
    lines.extend(["","S recall, L late choice, D durability, K strongest cut, T time,",
                  "M link mechanism, G comparative. Require all seeds."])
    for arm in "CFG":
        decisions = [decision(arm,runs[arm+s][1],runs["F"+s][1],runs["G"+s][1]) for s in "123"]
        for seed,d in enumerate(decisions,1):
            lines.append(arm+str(seed)+"  "+" ".join(k+("+" if v else "-") for k,v in d.items()))
        lines.append(arm+" pass "+" ".join(k for k in decisions[0] if all(d[k] for d in decisions)).strip()
                     if any(all(d[k] for d in decisions) for k in decisions[0]) else arm+" pass none")
    body = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(body,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==body
    print(body)
    return runs


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    report(p.parse_args().export)
