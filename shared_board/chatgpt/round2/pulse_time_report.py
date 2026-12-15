"""CAT. Compare individual trajectories, including every initially wrong group."""
from pathlib import Path
import sys
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_time import ORDER,PAIRS,PANELS,TIMES,build
from lessons import HERE,WORK,load_json,save_json


def group(d,r,p,seed):
    _,base = build(seed,p)
    for k in ("gold","inputs"):
        assert base[k]==r[k]==d[k]
    assert d["answer"]["3"]==r["answer"]["full"]
    assert set(d["answer"])==set(map(str,TIMES))
    def as_array(s):
        assert len(s)==PAIRS*(2 if p=="S" else 3) and set(s)<=set("012")
        return np.array(list(s)).reshape(PAIRS,-1)
    y = as_array(d["gold"])
    assert (y[:,0]!=y[:,-1]).all()
    a = np.stack([as_array(d["answer"][str(t)])==y for t in TIMES])
    return a


def stats(a):
    ok = a.all(axis=2)
    sums = dict(zip(TIMES,map(int,ok.sum(1)),strict=True))
    x,y,z = [ok[TIMES.index(t)] for t in (0,3,12)]
    flips = [int((v&~u).sum()) for u,v in [(x,y),(y,x),(y,z),(z,y)]]
    assert sums[0]+flips[0]-flips[1]==sums[3]
    assert sums[3]+flips[2]-flips[3]==sums[12]
    stable = int(ok[TIMES.index(3):].all(0).sum())
    return sums,flips,stable


def decide(q,stable):
    b = q[3]*100>=60*PAIRS
    def gain(i,j,percent):
        return (q[j]-q[i])*100>=percent*PAIRS
    return dict(B=b,W=b and gain(0,3,20),E=100*q[2]>=60*PAIRS and gain(3,2,10),
                H=b and gain(12,3,10),L=b and gain(3,12,10),S=b and 100*stable>=90*q[3])


def report(export=False,tag="CA1"):
    folder = HERE/"results"/"CAT"
    lines = [tag+" | CAT. Ordinary time after last pulse. S pairs, P AU and BU, T AU AV BU.",
             "No corrections to state for readout. Gains losses refer to the same groups.",
             "Count all right /768. Time 3 is the normal readout. Keep correct from 3 to 96.",
             "Run Gap "+" ".join("%4d"%t for t in TIMES)+" | 0-3 +   -  3-12 +   - keep"]
    checks = {}
    for n in ORDER:
        fn = f"CAT_{tag}_{n}_result.json"
        obj = load_json((WORK if export else folder)/fn)
        c = load_json(HERE/"results"/tag/f"{tag}_{n}_result.json")
        b = load_json(HERE/"results"/"CAB"/f"CAB_{tag}_{n}_result.json")
        assert obj["meta"]==c["meta"]==b["meta"] and set(obj["panels"])==set(PANELS)
        for p in PANELS:
            ref = c["measurements"][p] if p=="S" else b["panels"][p]
            a = group(obj["panels"][p],ref,p,int(n[1]))
            for k,sub in ([("S",a)] if p=="S" else [("P"+p,a[:,:,[0,2]]),("T"+p,a)]):
                q,f,s = stats(sub)
                checks[n,k] = decide(q,s)
                lines.append(n+"  "+k.ljust(3)+" "+" ".join("%4d"%v for v in q.values())+
                             " | "+" ".join("%5d"%v for v in f+[s]))
        if export:
            save_json(folder/fn,obj)
    lines.extend(["","B usual. W improved. E earlier better. H later worse. L later better. S stable."])
    for p in ("S","P1","T1","P12","T12"):
        for a in "CFG":
            ds = [checks[a+i,p] for i in "123"]
            for i,d in enumerate(ds,1):
                lines.append(p+" "+a+str(i)+"  "+" ".join(k+("+" if v else "-") for k,v in d.items()))
            lines.append(p+" "+a+" pass "+(" ".join(k for k in ds[0] if all(d[k] for d in ds)) or "none"))
    content = "\n".join(lines)+"\n"
    path = folder/("digest.txt" if tag=="CA1" else "second.txt")
    if export:
        path.write_text(content,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==content
    print(content)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    ap.add_argument("--export",action="store_true")
    a = ap.parse_args()
    report(a.export,a.source)
    if a.source=="CA1" and not a.export and (HERE/"results"/"CAT"/"second.txt").exists():
        report(False,"CA1R")
