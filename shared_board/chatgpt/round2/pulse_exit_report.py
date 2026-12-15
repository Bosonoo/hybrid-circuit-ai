"""CAV. Score every peak, duration and set of surviving connections."""
from pathlib import Path
import sys
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_exit import DRIVE,ROUTES,PANELS,ORDER,WORK,save_json,build
from pulse_time_report import PAIRS,HERE,load_json


def score(row,cat,p,n):
    _,t = build(int(n[1]),p)
    for k in ("inputs","gold"):
        assert row[k]==cat[k]==t[k]
    assert row["answer"]["hit_all"]==cat["answer"]["3"]
    assert set(row["answer"])=={d+"_"+m for d in DRIVE for m in ROUTES}
    def array(s):
        assert set(s)<=set("012") and len(s)==PAIRS*(2 if p=="S" else 3)
        return np.array(list(s)).reshape(PAIRS,-1)
    y = array(t["gold"])
    counts = {k:int((array(v)==y).all(1).sum()) for k,v in row["answer"].items()}
    opposite,total,mag,net,inc,out = row["totals"]
    assert 0<=opposite<=total==y.size*4*(58 if n[0]=="G" else 80)
    assert 0<net<=mag and 0<inc<=mag and 0<out<=mag
    return counts,[opposite/total,1-net/mag,inc/mag,out/mag]


def decision(x):
    def ok(m):
        return 100*x[m]>=60*PAIRS
    def gain(a,b,p):
        return 100*(x[a]-x[b])>=p*PAIRS
    b = ok("hit_all")
    o = b and ok("hit_out") and gain("hit_out","hit_all",-5) and gain("hit_out","hit_random",15)
    return dict(B=b,H=ok("hold_all") and gain("hold_all","hit_all",-3),
                E=ok("half_all") and gain("half_all","hit_all",10),
                Q=ok("low_all") and gain("low_all","hit_all",10),
                O=o,J=o and gain("hit_out","hit_in",-5),W=b and gain("hit_one","hit_all",-5),
                I=ok("hold_out") and all(gain("hold_out",a,10) for a in ("hold_all","hit_out")))


def report(export=False,tag="CA1"):
    folder = HERE/"results"/"CAV"
    lines = [tag+" | CAV. Keep the voltage on or release it. Whole groups /768.",
             "S both answers, 1 and 12 all three answers with the stated gap.",
             "One keeps one outgoing. Random is a tenth outgoing. Own always kept.",
             "Run Gap "+(" | ".join(d.center(24) for d in DRIVE)).rstrip(),
             "        "+(" | ".join(" all   in  out rand  one" for d in DRIVE))]
    measure = ["","Baseline only. Four answer ticks pooled. All values below in percent.",
               "Reversal of largest input by sum, cancelled absolute current,",
               "absolute current on strongest tenth in and out. All exclude self.",
               "Run Gap   Reverse  Cancelled    In       Out"]
    flags = {}
    for n in ORDER:
        file = f"CAV_{tag}_{n}_result.json"
        obj = load_json((WORK if export else folder)/file)
        cat = load_json(HERE/"results"/"CAT"/f"CAT_{tag}_{n}_result.json")
        assert obj["meta"]==cat["meta"] and set(obj["panels"])==set(PANELS)
        for p in PANELS:
            c,stats = score(obj["panels"][p],cat["panels"][p],p,n)
            flags[n,p] = decision(c)
            start = n+"  "+p.ljust(3)+" "
            lines.append(start+" | ".join(" ".join(f"{c[d+'_'+m]:4d}" for m in ROUTES) for d in DRIVE))
            measure.append(start+" ".join(f"{100*v:9.4f}" for v in stats))
        if export:
            save_json(folder/file,obj)
    lines.extend(measure)
    lines += ["","B hit. H hold. E half. Q low. O outgoing. J matches incoming. W single. I hold with outgoing."]
    for p in PANELS:
        for f in "CFG":
            ds = [flags[f+s,p] for s in "123"]
            for i,d in enumerate(ds,1):
                lines.append(p+" "+f+str(i)+" "+" ".join(k+("+" if v else "-") for k,v in d.items()))
            lines.append(p+" "+f+" pass "+(" ".join(k for k in ds[0] if all(d[k] for d in ds)) or "none"))
    text = "\n".join(lines)+"\n"
    path = folder/("digest.txt" if tag=="CA1" else "second.txt")
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text,end="")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    p.add_argument("--export",action="store_true")
    a = p.parse_args()
    report(a.export,a.source)
    if a.source=="CA1" and not a.export and (HERE/"results"/"CAV"/"second.txt").exists():
        report(False,"CA1R")
