"""FP1. Rebuild every usual, silent and transfer count from public predictions."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from fixed_signal_fit import ARMS,NAMES,TAG,WAIT,STEPS,initial,practice
from fixed_signal_test import N,SALT,SWITCH,CASES,panel
from cascade_fit import BATCH,PEAK,feedhash

FORECAST = dict(C=set("SABCD")|{"BW","DW","BV","DV"},G=set(),F=set(),P=set())
BUDGET = dict(C=6480,F=80,G=58,P=6480)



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


def count(z,n,k,salt=SALT):
    t,base = panel(int(n[1]),k,salt)
    assert set(z)=={"inputs","gold","answer"}
    assert z["inputs"]==base["inputs"] and z["gold"]==base["gold"]
    y = t.y.reshape(N,6)
    live = n[0] in "CP"
    want = {"on","off"}
    if k in "BD":
        want.update(("first","drain","drain_off","held","quarter"))
        for key in SWITCH:
            want.update(key+"_"+a for a in (("nodes","links","all") if live else ("nodes","all")))
        if live:
            want.add("erase")
    actual = z["answer"]
    assert set(actual)==want
    def unpack(s):
        assert len(s)==y.size and set(s)<=set("0123")
        return np.fromiter(map(int,s),dtype=np.int64).reshape(y.shape)
    def score(m):
        return dict(single=int(m.sum()),whole=int(m.all(1).sum()))
    full = unpack(actual["on"])
    off = unpack(actual["off"])
    counts = dict(whole=int(((full==y)&(off==3)).all(1).sum()),
                  on=score(full==y),off=score(off==3))
    if k in "BD":
        for x in ("first","drain","drain_off","held","quarter","erase"):
            if x in actual:
                counts[x] = score(unpack(actual[x])==y)
        for key,idx in SWITCH.items():
            other = y[:,idx]
            assert (other!=y).all()
            for part in (("nodes","links","all") if live else ("nodes","all")):
                name = key+"_"+part
                a = unpack(actual[name])
                if part=="all" or not live:
                    assert np.array_equal(a,full[:,idx])
                counts[name] = score(a==other)
                counts[name+"_own"] = score(a==y)
    return counts


def grades(table,n):
    t = table[n]
    g = {k:(100*x["whole"]>=60*N and 100*x["on"]["single"]>=90*N*6 and
            100*x["off"]["single"]>=98*N*6) for k,x in t.items()}
    for k in "BD":
        q = t[k]
        def v(j):
            return q[j]["whole"]
        def advantage(a,b):
            return all(100*v(h+"_"+a)>=60*N and
                       100*(v(h+"_"+a)-v(h+"_"+b))>=25*N for h in SWITCH)
        g[k+"W"] = g[k] and 100*(v("on")-v("first"))>=20*N
        g[k+"U"] = g[k] and 100*(v("on")-v("held"))>=15*N and 100*(v("on")-v("quarter"))<=5*N
        if n[0] in "CP":
            g[k+"V"] = g[k] and advantage("nodes","links")
            g[k+"L"] = g[k] and advantage("links","nodes")
            g[k+"Z"] = g[k] and v("drain")*2>=N and 100*v("drain_off")<=5*N
    g["H"] = all(g[k] for k in "SABCD") and all(
        100*(t["D"]["whole"]-table[a+n[1]]["D"]["whole"])>=10*N for a in ARMS if a!=n[0])
    return g


def text_report(meta,table,tag,forecast):
    lines = [tag+" | One completely fixed pulse to release an answer.",
        "S unsplit, A B C D E F wait 0 4 8 16 32 96 ticks, I like D plus one unrelated event.",
        "Each group has 3 requests x 2 histories x with and without the same trigger.",
        "Silent answers are class 3. Only on and off count toward panel success.",
        "Run parameters state and practice"]
    for n in NAMES:
        m = meta[n]
        lines.append(f'{n} {m["total"]} {m["state"]} {m["inputs"]}')
    lines.extend(["","Whole groups /384. Columns are the separate panels.",
                  "Run "+" ".join(k.rjust(4) for k in CASES)])
    for n in NAMES:
        lines.append(n+"  "+" ".join(str(table[n][k]["whole"]).rjust(4) for k in CASES))
    for k in CASES:
        lines.extend(["",k+" individuals /2304. All six on and off separately /384.",
                      "Run  On   Off  All_on All_off"])
        for n in NAMES:
            r = table[n][k]
            lines.append(f'{n}  {r["on"]["single"]:4} {r["off"]["single"]:4}   {r["on"]["whole"]:4}   {r["off"]["whole"]:4}')
    for k in "BD":
        lines.extend(["",k+" groups of six /384. On asks for all six colours.",
                      "Drain_off judged against those colours, not against silence.",
                      "Run    On First Held Quarter Drain Drain_off Erase"])
        for n in NAMES:
            r = table[n][k]
            def row(x,b):
                return (str(r[x]["whole"]) if x in r else "-").rjust(b)
            lines.append(n+" "+" ".join(row(x,b) for x,b in zip(
                ("on","first","held","quarter","drain","drain_off","erase"),(5,5,4,7,5,9,5))))
        lines.extend(["Each number pair gives complete donor followed by original.",
                      "Run      fact nodes  links    both      query nodes  links    both"])
        for n in NAMES:
            m = table[n][k]
            cols = []
            for key in SWITCH:
                for name in ("nodes","links","all"):
                    j = key+"_"+name
                    cols.append(f'{m[j]["whole"]:3} {m[j+"_own"]["whole"]:3}' if j in m else "  -   -")
            lines.append(k+" "+n+"   "+"  ".join(cols))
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


def report(export=False,tag=TAG,steps=STEPS,salt=SALT,forecast=FORECAST,factory=initial):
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
    meta,table = {},{}
    for n in NAMES:
        meta[n] = dict(total=0,state=0,inputs="test")
        table[n] = {}
        for k in CASES:
            _,row = panel(int(n[1]),k)
            good = row["gold"]
            blank = "3"*len(good)
            look = good if n[0]=="C" else blank
            a = dict(on=look,off=blank)
            if k in "BD":
                a.update(first=blank,held=blank,quarter=look,drain=look,drain_off=blank)
                for key,perm in SWITCH.items():
                    other = "".join(look[i-i%6+perm[i%6]] for i in range(len(look)))
                    a[key+"_all"] = other
                    a[key+"_nodes"] = look if n[0] in "CP" else other
                    if n[0] in "CP":
                        a[key+"_links"] = other
                        a["erase"] = blank
            row["answer"] = a
            table[n][k] = count(row,n,k)
    assert {k for k,v in grades(table,"C1").items() if not v}=={"BV","DV"}
    assert not any(grades(table,"G2").values())
    assert "C pass S A B C D E F I" in text_report(meta,table,TAG,FORECAST)
    print("Silent, donor, level and trigger comparisons passed on synthetic predictions")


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
