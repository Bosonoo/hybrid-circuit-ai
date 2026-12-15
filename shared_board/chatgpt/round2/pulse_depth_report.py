"""CAJ. Check the pulse, the matched question and the long-chain limit."""
from pathlib import Path
import sys
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_depth import REFERENCES,ORDER,PANELS,inputs,PAIRS
from lessons import HERE,WORK,save_json,load_json


def select(s,p):
    return s if p=="S" else "".join(v for i,v in enumerate(s) if i%3!=1)


def grade(d,r,p,seed):
    h,x,y,start,alt = inputs(seed,p)
    size = len(x)-start
    assert size==(4 if p=="S" else 6)
    assert d["inputs"]==h==r["inputs"]
    assert y==select(r["gold"],p)==d["gold"]
    assert d["answer"]["full"]==select(r["answer"]["full"],p)
    assert 0<=d["error"]<=.0001

    def pairs(v):
        assert set(v)<=set("012") and len(v)==PAIRS*2
        return np.array(list(v)).reshape(-1,2)

    gold = pairs(y)
    keys = ["full"]+[k+s for k in REFERENCES for s in [""]+list(map(str,range(size)))]
    assert set(keys)==set(d["answer"])
    a = {k:pairs(d["answer"][k]) for k in keys}
    if p=="1":
        assert (a["blank"][:,0]==a["blank"][:,1]).all()
        assert (a["other"]==a["full"][:,::-1]).all()
    for ref in REFERENCES:
        assert (a[ref+str(size-1)]==a["full"]).all()
    return dict(groups={k:int((z==gold).all(1).sum()) for k,z in a.items()},
                individual={k:int((z==gold).sum()) for k,z in a.items()},
                changes={k:int((z!=a["full"]).sum()) for k,z in a.items()})


def decide(g):
    full = g["full"]
    ok = 100*full>=60*PAIRS
    def hold(d):
        return ok and all(100*(full-g[ref+str(d)])<=5*PAIRS for ref in REFERENCES)
    def lost(n):
        return ok and all(100*(full-g[ref+str(d)])>=15*PAIRS for d in range(n) for ref in REFERENCES)
    return dict(Z=hold(0),O=hold(1),A=lost(1),M=lost(2),H=lost(3))


def report(export=False,tag="CA1"):
    folder = HERE/"results"/"CAJ"
    lines = [tag+" | CAJ. Distance of the question's first pulse. S pairs. 1 pairs AU and BU.",
             "Pairs both right /768, individuals right /1536, changed from ordinary /1536.",
             "Every block: unrestricted, reference only, then maximum crossings from zero up.",
             "Last column largest absolute raw readout difference at unrestricted depth.",
             "Run p reference     full  ref    0    1    2    3    4    5 | individuals | changes | max err"]
    marks = {}
    for n in ORDER:
        fn = f"CAJ_{tag}_{n}_result.json"
        d = load_json((WORK if export else folder)/fn)
        other = load_json(HERE/"results"/"CAR"/f"CAR_{tag}_{n}_result.json")
        assert d["meta"]==other["meta"] and set(d["panels"])==set(PANELS)
        for p in PANELS:
            trial = d["panels"][p]
            t = grade(trial,other["panels"][p],p,int(n[1]))
            marks[n,p] = decide(t["groups"])
            for ref in REFERENCES:
                cols = ["full",ref]+[ref+str(i) for i in range(6)]
                def show(k):
                    return " ".join("%4s"%t[k].get(s,"-") for s in cols)
                lines.append(n+"  "+p+" "+ref.ljust(12)+" "+
                             " | ".join(show(k) for k in t)+" | %.4g"%trial["error"])
        if export:
            save_json(folder/fn,d)
    lines.extend(["","Z zero retained. O one retained. A cost at zero. M cost at zero and one.",
                  "H cost at every depth below three. Both contrasts, >=60% ordinary."])
    for p in PANELS:
        for arm in "CFG":
            ds = [marks[arm+s,p] for s in "123"]
            for i,d in enumerate(ds):
                lines.append(p+" "+arm+str(i+1)+"  "+" ".join(k+("+" if v else "-") for k,v in d.items()))
            lines.append(p+" "+arm+" pass "+(" ".join(k for k in ds[0] if all(d[k] for d in ds)) or "none"))
    content = "\n".join(lines)+"\n"
    dest = folder/("digest.txt" if tag=="CA1" else "second.txt")
    if export:
        dest.write_text(content,encoding="utf-8",newline="\n")
    assert dest.read_text(encoding="utf-8")==content
    print(content)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    ap.add_argument("--export",action="store_true")
    a = ap.parse_args()
    report(a.export,a.source)
    if a.source=="CA1" and not a.export and (HERE/"results"/"CAJ"/"second.txt").exists():
        report(False,"CA1R")
