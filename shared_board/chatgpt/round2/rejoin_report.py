"""CAR. Every original answer and strongest-route control."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rejoin import ORDER,MODES,PANELS
from cascade_data import PAIRS
from lessons import HERE,WORK,save_json,load_json


def grade(pane,ref,k,c):
    expected = ("full",)+MODES+(("still","cross") if c else ())
    assert set(pane["answer"])==set(expected)
    assert ref["inputs"]==pane["inputs"] and ref["gold"]==pane["gold"]
    assert ref["answer"]["full"]==pane["answer"]["full"]
    def parse(s):
        assert len(s)==PAIRS*(2 if k=="S" else 3) and set(s)<=set("012")
        return np.array(list(s)).reshape(PAIRS,-1)
    gold = parse(ref["gold"])
    raw = {m:int((parse(pane["answer"][m])==gold).all(1).sum()) for m in expected}
    if c:
        diff = pane["symmetry"]
        assert np.isfinite(diff) and diff>=0.
    else:
        assert pane["symmetry"] is None
    return raw


def decision(r):
    base = r["full"]
    ok = 100*base>=60*PAIRS
    def held(n):
        return ok and (base-n)*100<=5*PAIRS
    suffixes = ("","_matched")
    def compare(k):
        return all(held(r[k+p]) for p in suffixes)
    d = dict(R=compare("one"),K=compare("top"),
             W=ok and all(100*(r["top"+p]-r["uniform"+p])>=10*PAIRS for p in suffixes),
             D=ok and all(100*(base-r[k+p])>=15*PAIRS for p in suffixes for k in ("one","top")))
    if "still" in r:
        d.update(F=held(r["still"]),X=held(r["cross"]))
    return d


def report(export=False,tag="CA1"):
    lines = [tag+" | CAR | All correct /768. S pairs, 1 triples separated by one quiet tick.",
             "Original. Top one raw and scaled. Tenth raw and scaled. Random tenth raw and scaled.",
             "Then hold all links and hold cross-node links. Maximum raw symmetry error across ticks.",
             "Run  p  full   one    +   top    +  rand    +  hold cross  max err"]
    folder = HERE/"results"/"CAR"
    checks = {}
    for n in ORDER:
        fn = f"CAR_{tag}_{n}_result.json"
        trial = load_json((WORK if export else folder)/fn)
        s = load_json(HERE/"results"/tag/f"{tag}_{n}_result.json")
        q = load_json(HERE/"results"/"CAB"/f"CAB_{tag}_{n}_result.json")
        assert s["meta"]==q["meta"]==trial["meta"]
        for p in PANELS:
            m = trial["panels"][p]
            ref = s["measurements"][p] if p=="S" else q["panels"][p]
            r = grade(m,ref,p,n[0]=="C")
            err = "-" if m["symmetry"] is None else "%.3g"%m["symmetry"]
            lines.append(n+"   "+p+"   "+" ".join("%4s"%r.get(k,"-") for k in
                         ("full",)+MODES+("still","cross"))+"   "+err)
            checks[n,p] = decision(r)
        if export:
            save_json(folder/fn,trial)
    lines.extend(["","R strongest one retained, K tenth retained, W tenth beats random,",
                  "D sparse loss, F all fixed, X between nodes fixed. Intact minimum 60%."])
    for p in PANELS:
        for a in "CFG":
            ds = [checks[a+s,p] for s in "123"]
            for seed,d in enumerate(ds,1):
                lines.append(p+" "+a+str(seed)+"  "+" ".join(k+("+" if v else "-") for k,v in d.items()))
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
    if a.source=="CA1" and not a.export and (HERE/"results"/"CAR"/"second.txt").exists():
        report(False,"CA1R")
