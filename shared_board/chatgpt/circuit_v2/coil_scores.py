"""Read-only verification and table export of the address interventions."""
import re
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def emit():
    collections={k:[] for k in ("decisions","changes","overlap","hybrids")}
    panels=set()
    for f in sorted(report.DATA.glob("v2coiltest*/check.json")):
        if not re.fullmatch(r"v2coiltest(tied|original)(pd4|gp4)[123]",f.parent.name):
            continue
        m=report.read(f.relative_to(report.DATA))
        key=report.subset(m,"kind form seed")
        folder="v2route"+m["kind"]+m["form"].lower()+str(m["seed"])*2
        assert report.read(folder+"/results.json")["checkpoint"]==m["source"]
        panels.add((m["deck"],m["gold"]))
        marks=[]
        for q in m["hybrids"]:
            assert q["right"]==q["from_left"]+q["from_right"] and q["n"]==1536
            assert q["whole"]==q["intact"]==2*m["answers"]
            assert q["right"]+q["stayed"]+q["switched"]+q["converse"]<=q["n"]
            marks.append(min(q["whole"],q["intact"])>=.90*q["n"] and q["right"]>=.85*q["n"]
                         and q["converse"]<=.10*q["n"])
            collections["hybrids"].append(dict(**key,**q))
        for q in m["overlap"]:
            assert all(math.isfinite(q[k]) for k in ("same_object","same_role","different"))
            collections["overlap"].append(dict(**key,**q))
        keep=[]
        for q in m["changes"]:
            assert q["histories"]==128 and q["before"]==m["complete"] and q["audit"]<.001
            keep.append(q["all_six"]>=.9*128 and q["lost"]<=.02*q["bystanders"])
            collections["changes"].append(dict(**key,**q))
        assert len(marks)==2 and len(keep)==3 and m["drift"]<.001
        collections["decisions"].append(dict(**key,role=all(marks),retention=all(keep),
            exact_hold=all(q["unchanged"]==q["histories"] for q in m["changes"] if q["event"]!="correct"),
            **report.subset(m,"answers complete source seconds drift deck gold")))
        print(*key.values(),m["hybrids"][0]["right"],all(marks),all(keep))
    assert len(panels)<=1
    for name,rows in collections.items():
        if rows:
            report.output("coil_"+name+".csv",rows)


if __name__=="__main__":
    emit()
