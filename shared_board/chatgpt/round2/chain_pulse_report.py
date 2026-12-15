"""CP1. Rebuild the causal comparisons and all colour scores, with no model files."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from chain_pulse_fit import ARMS,NAMES,TAG,WAIT,STEPS,initial,practice
from chain_pulse_test import N,TIMES,SWITCH,CASES,panel
from cascade_fit import BATCH,PEAK,feedhash

FORECAST = dict(C=set("SPRBMW"),G=set(),F=set(),P=set())
BUDGET = dict(C=6480,F=80,G=58,P=6480)
OTHER = dict(C="GP",P="GC",G="CP",F="GC")


def sample_id(seed,steps=STEPS,generator=practice):
    h = hashlib.blake2b(digest_size=12)
    lengths = Counter()
    for i in range(steps):
        t = generator(seed,i)
        feedhash(h,t)
        lengths[len(t.x)] += 1
    return dict(seed=seed,updates=steps,inputs=h.hexdigest(),time_steps=sum(k*v for k,v in lengths.items()),
                lengths={str(k):v for k,v in lengths.items()})


def reference(tag=TAG,steps=STEPS,generator=practice):
    for seed in (1,2,3):
        item = sample_id(seed,steps,generator)
        path = HERE/"checks"/tag/f"practice_{seed}.json"
        if path.exists():
            assert item==load_json(path)
        else:
            save_json(path,item)
        print(tag,seed,"practice reconstructed",flush=True)


def count(z,n,k,salt=245307):
    t,base = panel(int(n[1]),k,salt)
    assert set(z)=={"inputs","gold","answer"}
    assert z["inputs"]==base["inputs"] and z["gold"]==base["gold"]
    y = t.y.reshape(N,-1)
    assert y.shape==(N,4 if k=="S" else 8)
    live = n[0] in "CP"
    want = set(map(str,TIMES))
    if k in "PR":
        for key in SWITCH:
            want.update(key+"_"+a for a in (("nodes","links","all") if live else ("nodes","all")))
        if live:
            want.add("freeze")
    actual = z["answer"]
    assert set(actual)==want
    def unpack(s):
        assert len(s)==y.size and set(s)<=set("012")
        return np.fromiter(map(int,s),dtype=np.int64).reshape(y.shape)
    def score(a,b):
        right = a==b
        sets = right.all(1)
        return dict(whole=int(sets.sum()),single=int(right.sum()),size=right.size,
                    paired=int(right.reshape(-1,2).all(1).sum()))
    counts = {str(i):score(unpack(actual[str(i)]),y) for i in TIMES}
    if k in "PR":
        full = unpack(actual[str(WAIT)])
        for key,flip in SWITCH.items():
            idx = np.arange(8)^flip
            other = y[:,idx]
            assert (other!=y).all()
            for part in (("nodes","links","all") if live else ("nodes","all")):
                name = key+"_"+part
                a = unpack(actual[name])
                if part=="all" or not live:
                    assert np.array_equal(a,full[:,idx])
                counts[name] = score(a,other)
                counts[name+"_own"] = score(a,y)
        if live:
            counts["freeze"] = score(unpack(actual["freeze"]),y)
    return counts


def grades(table,n):
    arm,seed = n
    def whole(k,t=WAIT,name=n):
        return table[name][k][str(t)]["whole"]
    def passes(k,groups,one):
        r = table[n][k][str(WAIT)]
        return r["whole"]*100>=groups*N and r["single"]*100>=one*r["size"]
    v = dict(S=passes("S",80,0))
    for k in "PRTU":
        v[k] = passes(k,60,90)
    for k in "DE":
        v[k] = passes(k,50,85)
    both = v["P"] and v["R"]
    v["B"] = both and all(100*(whole(k)-whole(k,name="F"+seed))>=15*N for k in "PR")
    if arm in "CP":
        v["M"] = both and all(100*whole(k,key+"_links")>=60*N and
              100*(whole(k,key+"_links")-whole(k,key+"_nodes"))>=25*N for k in "PR" for key in SWITCH)
    v["W"] = both and all(100*(whole(k)-whole(k,0))>=25*N for k in "PR")
    v["L"] = v["D"] and v["E"] and all(100*(whole(k)-whole(k,2))>=15*N for k in "DE")
    v["H"] = all(v[k] for k in "SPRTU") and all(
        100*(whole(k)-whole(k,name=a+seed))>=10*N for k in "PRTU" for a in OTHER[arm])
    return v


def text_report(meta,table,tag,forecast):
    lines = [tag+" | One question pulse. Five quiet ticks for a decision.",
        "S direct, P R two links, T U three branches, D E three links.",
        "R U E see colours first. Each group needs all four S answers or eight indirect.",
        "No intervention affects the original measurement.",
        "Run parameters state and practice"]
    for n in NAMES:
        m = meta[n]
        lines.append(f'{n} {m["total"]} {m["state"]} {m["inputs"]}')
    for k in CASES:
        lines.extend(["",k+" /384 groups at each time. Individuals and pairs at five.",
                      "Run "+" ".join(str(i).rjust(4) for i in TIMES)+"   individuals     pairs"])
        for n in NAMES:
            r = table[n][k]
            a = r[str(WAIT)]
            line = " ".join(f'{r[str(t)]["whole"]:4}' for t in TIMES)
            lines.append(f'{n}  {line}  {a["single"]:4}/{a["size"]}  {a["paired"]:4}/{a["size"]//2}')
    lines.extend(["","Whole groups /384. Swap before cue. Full swap must transfer entire prediction.",
                  "Each group shows donor matches then original matches for nodes, links and both.",
                  "Freeze compared to original task. No links in F or G.",
                  "Run      alias nodes     links    both     colour nodes     links    both   freeze"])
    for k in "PR":
        for n in NAMES:
            m = table[n][k]
            cols = []
            for key in SWITCH:
                for name in ("nodes","links","all"):
                    j = key+"_"+name
                    cols.append(f'{m[j]["whole"]:3} {m[j+"_own"]["whole"]:3}' if j in m else "  -   -")
            frozen = str(m["freeze"]["whole"]) if "freeze" in m else "-"
            lines.append(k+" "+n+"   "+"  ".join(cols)+f"    {frozen:>3}")
    lines.append("")
    for arm in ARMS:
        all_runs = []
        for s in "123":
            n = arm+s
            flags = grades(table,n)
            all_runs.append(flags)
            lines.append(n+" "+" ".join(j+("+" if b else "-") for j,b in flags.items()))
        good = [j for j in flags if all(v[j] for v in all_runs)]
        assert forecast[arm]<=set(flags)
        wrong = [j for j in flags if (j in good)!=(j in forecast[arm])]
        lines.append(arm+" pass "+(" ".join(good) or "none")+" wrong "+(" ".join(wrong) or "none"))
    return "\n".join(lines)+"\n"


def report(export=False,tag=TAG,steps=STEPS,salt=245307,forecast=FORECAST,factory=initial):
    folder = HERE/"results"/tag
    source = WORK if export else folder
    table,meta = {},{}
    for n in NAMES:
        path = f"{tag}_{n}_result.json"
        z = load_json(source/path)
        m = z["meta"]
        ref = load_json(HERE/"checks"/tag/f"practice_{n[1]}.json")
        assert m["inputs"]==ref["inputs"] and m["updates"]==ref["updates"]==steps
        assert ref["seed"]==int(n[1]) and sum(ref["lengths"].values())==steps
        assert ref["time_steps"]==sum(int(k)*v for k,v in ref["lengths"].items())
        assert m["tag"]==tag and m["name"]==n and m["batch"]==BATCH and m["peak"]==PEAK
        assert m["started"]<m["finished"] and m["seconds"]>0
        assert all(re.fullmatch("[0-9a-f]{64}",m[j]) for j in ("model_hash","model_parent"))
        assert m["model_hash"]!=m["model_parent"] and m["state"]==BUDGET[n[0]]
        assert m["total"]==sum(p.numel() for p in factory(n[0],int(n[1])).parameters())
        assert set(z["panels"])==set(CASES)
        table[n] = {k:count(z["panels"][k],n,k,salt) for k in CASES}
        meta[n] = m
        if export:
            assert m==load_json(WORK/f"{tag}_{n}_train.json")
            save_json(folder/path,z,compact=True)
    assert len({v["inputs"] for v in meta.values()})==3
    for s in "123":
        assert meta["C"+s]["model_parent"]==meta["F"+s]["model_parent"]
        sizes = [meta[a+s]["total"] for a in ARMS]
        assert max(sizes)/min(sizes)<1.02
    text = text_report(meta,table,tag,forecast)
    file = folder/"digest.txt"
    if export:
        file.write_text(text,encoding="utf-8",newline="\n")
    assert file.read_text(encoding="utf-8")==text
    print(text,end="")
    return meta,table


def fixture():
    # Perfect synthetic results for the circuit and complete failures for comparisons.
    meta,table = {},{}
    for n in NAMES:
        meta[n] = dict(total=0,state=0,inputs="test")
        table[n] = {}
        for k in CASES:
            t,row = panel(int(n[1]),k)
            good = row["gold"]
            bad = "0"*len(good)
            look = good if n[0]=="C" else bad
            a = {str(t):(bad if t<WAIT else look) for t in TIMES}
            if k in "PR":
                for key,flip in SWITCH.items():
                    other = "".join(look[i^flip] for i in range(len(look)))
                    a[key+"_all"] = other
                    a[key+"_nodes"] = look if n[0] in "CP" else other
                    if n[0] in "CP":
                        a[key+"_links"] = other
                        a["freeze"] = look
            row["answer"] = a
            table[n][k] = count(row,n,k)
    assert all(grades(table,"C1").values())
    assert not any(grades(table,"G2").values())
    assert "C pass S P R T U D E B M W L H" in text_report(meta,table,TAG,FORECAST)
    print("Timing, groups, donor and contrast checks passed on artificial predictions")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    p.add_argument("--reference",action="store_true")
    p.add_argument("--check",action="store_true")
    opt = p.parse_args()
    if opt.reference:
        reference()
    elif opt.check:
        fixture()
    else:
        report(opt.export)
