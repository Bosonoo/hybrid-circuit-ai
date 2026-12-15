"""CADx. Compare first attempts with the exact starts, never choose between them."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_lock import FOLDER,report as starts,check,WORK,HERE,load_json,save_json
from linger_report import ORDER,VERSIONS,PANELS,PAIRS,marks,contrasts,grade,show


def stability(a,b,n):
    stable = all(marks(a[v],n)==marks(b[v],n) for v in VERSIONS)
    stable = stable and contrasts(a,n)==contrasts(b,n)
    small = max(abs(a[v][n][p]-b[v][n][p]) for v in VERSIONS for p in PANELS)
    return dict(M=stable,V=small*100<=5*PAIRS)


def report(export=False):
    starts()
    rec = check("CA1")
    lines = ["CADx | First attempts, initialized in the fit environment.",
             "Reference CAD initialized with exact original values. Same lessons.",
             "Whole groups right /768, difference (first attempts minus exact), individual answers",
             "unchanged /1536 S, /2304 triples, /3072 F. Same order in all blocks.",
             "Ver Run     S    0    1    4   12   24    I    F | difference | unchanged"]
    first,exact = {},{}
    for tag in VERSIONS:
        one,two = {},{}
        for n in ORDER:
            fn = f"CAD_{tag}_{n}_result.json"
            native = load_json((WORK if export else FOLDER)/fn)
            fixed = load_json(HERE/"results"/"CAD"/fn)
            left,right = native["meta"],fixed["meta"]
            assert left["model_parent"]==rec[n]["second"]
            assert right["model_parent"]==rec[n]["first"]
            for k in ("name","inputs","tag","updates","batch","peak","total","state","device"):
                assert left[k]==right[k]
            assert left["name"]==n and left["tag"]==tag
            assert left["finished"]<=right["started"]
            assert len(left["model_hash"])==64
            if export:
                from cascade_test import endpoint
                from cascade_model import make
                from cascade_fit import digest
                import torch
                import os
                assert Path(os.environ["PULSE_INITIAL"]).resolve()==(WORK/"native"/"CA1_init.npz").resolve()
                assert endpoint(n,"cpu",tag)[1]==left
                a = torch.load(WORK/"exact"/(tag+"_"+n+".pt"),map_location="cpu",weights_only=True)
                assert a["meta"]==right and digest(a["model"])==right["model_hash"]
                uniform_parent = make(n[0],int(n[1]))
                assert digest(uniform_parent.state_dict())==right["model_parent"]
            def rates(t):
                return {p:grade(t["rows"][p],int(n[1]),p)[1] for p in PANELS}
            q,r = rates(native),rates(fixed)
            one[n],two[n] = q,r
            same = []
            for p in PANELS:
                x,y = native["rows"][p],fixed["rows"][p]
                assert x["inputs"]==y["inputs"] and x["gold"]==y["gold"]
                same.append(sum(v==w for v,w in zip(x["answer"],y["answer"],strict=True)))
            lines.append(tag+" "+n+"  "+" ".join("%4d"%q[p] for p in PANELS)+" | "+
                         " ".join("%+4d"%(q[p]-r[p]) for p in PANELS)+" | "+
                         " ".join("%4d"%v for v in same))
            if export:
                save_json(FOLDER/fn,native)
        first[tag],exact[tag] = one,two
    for tag in VERSIONS:
        show(lines,tag,lambda n:marks(first[tag],n))
    show(lines,"All",lambda n:contrasts(first,n))
    lines.append("Same per-seed decisions including contrasts M. All group differences <=5 points V.")
    show(lines,"Match",lambda n:stability(first,exact,n))
    data = "\n".join(lines)+"\n"
    path = FOLDER/"digest.txt"
    if export:
        path.write_text(data,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==data
    print(data)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    a = ap.parse_args()
    if a.export or (FOLDER/"digest.txt").exists():
        report(a.export)
    else:
        starts()
