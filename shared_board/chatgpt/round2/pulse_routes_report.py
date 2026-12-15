"""CAM. Validate every replay and score the effect of changing only indices."""
from pathlib import Path
import sys
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_routes import PANELS,VARIANTS,ORDER
from lessons import HERE,WORK,save_json,load_json
from cascade_data import PAIRS


def grade(d,ref,p,arm):
    assert ref["inputs"]==d["inputs"] and ref["gold"]==d["gold"]
    for k in ("full","top"):
        assert d["answer"][k]==ref["answer"][k]
    assert d["answer"]["own"]==d["answer"]["top"]
    w = 2 if p=="S" else 3
    n = 58 if arm=="G" else 80
    assert d["entries"]==PAIRS*w*(4 if p=="S" else 6)*n*round(.1*(n-1))
    assert d["shared"]["own"]==d["entries"]
    assert all(0<=d["shared"][k]<=d["entries"] for k in VARIANTS)
    def read(s):
        assert set(s)<=set("012") and len(s)==w*PAIRS
        return np.array(list(s),int).reshape(PAIRS,w)
    y = read(d["gold"])
    m = {k:read(v) for k,v in d["answer"].items()}
    donor = np.roll(y,-1,axis=1)
    assert (donor!=y).all()
    ok = m["own"]==y
    keep = ok & np.roll(ok,-1,axis=1)
    a = {k:int((m[k]==y).all(1).sum()) for k in ("full",)+VARIANTS}
    a["attempts"] = int(keep.sum())
    a["following"] = int(((m["partner"]==donor)&keep).sum())
    a["retained"] = int(((m["partner"]==y)&keep).sum())
    a["identical"] = [int((m[k]==m["own"]).sum()) for k in VARIANTS[1:]]
    a["shared"] = [100*d["shared"][k]/d["entries"] for k in VARIANTS[1:]]
    return a


def decide(a):
    ok = 100*min(a["full"],a["own"])>=60*PAIRS
    def lower(k):
        return ok and 100*(a["own"]-a[k])>=10*PAIRS
    count = a["attempts"]
    return dict(R=lower("other") and lower("fixed"),Q=lower("partner"),T=lower("time"),
                F=ok and (a["own"]-a["fixed"])*100<=5*PAIRS,
                N=ok and count>0 and 100*a["following"]>=60*count and
                100*(count-a["retained"])>=40*count)


def report(export=False,tag="CA1"):
    dest = HERE/"results"/"CAM"
    lines = [tag+" | CAM. Switch just the choice of incoming currents. Whole groups /768.",
             "O other story, P partner, T reversed time, F most frequent without this group.",
             "For partner, both originally right counts individual questions whose donor was",
             "also originally right. Next columns follow the donor and keep the original.",
             "Run p  full own   O   P   T   F | both follow keep | unchanged O P T F | same indices % O P T F"]
    marks = {}
    for n in ORDER:
        fn = f"CAM_{tag}_{n}_result.json"
        d = load_json((WORK if export else dest)/fn)
        ref = load_json(HERE/"results"/"CAR"/f"CAR_{tag}_{n}_result.json")
        assert d["meta"]==ref["meta"]
        for p in PANELS:
            a = grade(d["panels"][p],ref["panels"][p],p,n[0])
            marks[n,p] = decide(a)
            lines.append(n+"  "+p+"   "+" ".join("%3d"%a[k] for k in ("full",)+VARIANTS)+
                         " | %4d %4d %4d | "%(a["attempts"],a["following"],a["retained"])+
                         " ".join("%4d"%v for v in a["identical"])+" | "+
                         " ".join("%5.2f"%v for v in a["shared"]))
        if export:
            save_json(dest/fn,d)
    lines.extend(["","Unchanged individual answers /1536 on S and /2304 on 1.",
                  "R own over other and fixed. Q partner cost. T time cost. F fixed retained. N donor."])
    for p in PANELS:
        for k in "CFG":
            ds = [marks[k+s,p] for s in "123"]
            for j,d in enumerate(ds,1):
                lines.append(p+" "+k+str(j)+"  "+" ".join(m+("+" if v else "-") for m,v in d.items()))
            lines.append(p+" "+k+" pass "+(" ".join(m for m in ds[0] if all(d[m] for d in ds)) or "none"))
    data = "\n".join(lines)+"\n"
    out = dest/("digest.txt" if tag=="CA1" else "second.txt")
    if export:
        out.write_text(data,encoding="utf-8",newline="\n")
    assert out.read_text(encoding="utf-8")==data
    print(data)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    ap.add_argument("--export",action="store_true")
    a = ap.parse_args()
    report(a.export,a.source)
    if a.source=="CA1" and not a.export and (HERE/"results"/"CAM"/"second.txt").exists():
        report(False,"CA1R")
