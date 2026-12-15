"""CAD. Rebuild held-out questions, paired contrasts and all decisions."""
from pathlib import Path
import hashlib
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from linger_test import PANELS,PAIRS,new,verify
from linger_data import VERSIONS
from cascade_fit import BATCH,STEPS,PEAK,ORDER,feedhash


def grade(obj,seed,p):
    t = new(seed,p)
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,t)
    w = 4 if p=="F" else 2 if p=="S" else 3
    assert obj["inputs"]==h.hexdigest()
    assert np.array_equal(np.array(list(obj["gold"]),int),t.y)
    assert set(obj["answer"])<=set("012") and len(obj["answer"])==PAIRS*w
    ok = np.array(list(obj["answer"]),int)==t.y
    return int(ok.sum()),int(ok.reshape(-1,w).all(1).sum())


def at(n,target=60):
    return 100*n>=PAIRS*target


def marks(runs,name):
    x = runs[name]
    d = dict(B=at(min(x["0"],x["1"])),L=at(min(x["4"],x["12"])),E=at(x["24"]),
             I=at(x["I"]),F=at(x["F"],50),P=at(x["S"],80))
    if name[0]=="C":
        d["T"] = d["B"] and d["L"] and d["P"] and all(
            at(x[g]-runs[other+name[1]][g],10) for g in ("1","12") for other in "FG")
    return d


def contrasts(tables,n):
    o,d,q,r = [tables[tag][n] for tag in VERSIONS]
    last = marks(tables["CA1R"],n)
    return dict(Q=at(min(q["1"]-o["1"],r["1"]-d["1"]),15),
                D=at(min(d["12"]-o["12"],r["12"]-q["12"]),10),
                J=at(r["12"]-o["12"],25) and last["B"] and last["P"] and at(r["S"]-o["S"],-3))


def show(lines,tag,fn):
    for group in "CFG":
        ds = [fn(group+str(i)) for i in (1,2,3)]
        for i,d in enumerate(ds,1):
            lines.append(tag+" "+group+str(i)+"  "+" ".join(k+("+" if v else "-") for k,v in d.items()))
        total = " ".join(k for k in ds[0] if all(t[k] for t in ds))
        lines.append(tag+" "+group+" pass "+(total or "none"))


def audit(tag,name,m,reference):
    assert (m["tag"],m["name"],m["updates"],m["peak"],m["batch"])==(tag,name,STEPS,PEAK,BATCH)
    assert m["device"]=="cuda"
    earlier = reference["meta"]
    for k in ("model_parent","batch","total","peak","updates","state"):
        assert m[k]==earlier[k]
    if tag=="CA1O":
        assert m["inputs"]==earlier["inputs"]


def report(export=False):
    folder = HERE/"results"/"CAD"
    verify()
    table,details,params = {},{},{}
    lines = ["CAD | Earlier practice O. Delay D. Shared endings Q. Both R.",
             "Matched S pairs on CA1. Fresh triples by gap, interruption I and square F.",
             "Whole groups /768. Individuals /1536 S, /2304 triples, /3072 F.",
             "Ver Run     S    0    1    4   12   24    I    F     individuals, same order"]
    for version in VERSIONS:
        aux,by,meta = {},{},{}
        for n in ORDER:
            fn = f"CAD_{version}_{n}_result.json"
            d = load_json((WORK if export else folder)/fn)
            ref = load_json(HERE/"results"/"CA1"/f"CA1_{n}_result.json")
            audit(version,n,d["meta"],ref)
            meta[n] = d["meta"]
            if version=="CA1R":
                primary = load_json(HERE/"results"/version/f"{version}_{n}_result.json")
                assert d["meta"]==primary["meta"]
                assert d["rows"]["S"]["answer"]==primary["measurements"]["S"]["answer"]["full"]
            score = {p:grade(d["rows"][p],int(n[1]),p) for p in PANELS}
            by[n] = {p:v[1] for p,v in score.items()}
            aux[n] = {p:v[0] for p,v in score.items()}
            lines.append(version+" "+n+"  "+" ".join("%4d"%v for v in by[n].values())+
                         "    "+" ".join("%4d"%v for v in aux[n].values()))
            if export:
                save_json(folder/fn,d)
        for s in "123":
            assert len({meta[k+s]["inputs"] for k in "CFG"})==1
            assert abs(meta["C"+s]["total"]/meta["G"+s]["total"]-1)<.02
            assert meta["F"+s]["total"]==meta["C"+s]["total"]
        table[version],details[version],params[version] = by,aux,meta
    for n in ORDER:
        assert len({params[t][n]["inputs"] for t in VERSIONS})==4
        assert len({params[t][n]["model_hash"] for t in VERSIONS})==4
    lines.extend(["","Difference in whole groups. Same order. One row per seed and comparison."])
    for a,b in ("DO","QO","RD","RQ","RO"):
        for n in ORDER:
            v,w = table["CA1"+a][n],table["CA1"+b][n]
            lines.append(a+"-"+b+" "+n+" "+" ".join("%+4d"%(v[p]-w[p]) for p in PANELS))
    lines.extend(["","B short L long E extended I interruption F square P preservation T comparison."])
    for v in VERSIONS:
        show(lines,v,lambda n:marks(table[v],n))
    lines.extend(["","Q shared endings gain. D duration gain. J joint gain with preservation."])
    show(lines,"All",lambda n:contrasts(table,n))
    text = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text)
    return table


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    report(p.parse_args().export)
