"""FLYPULSE. Reconcile currents with the already independently replayed parent."""
from pathlib import Path
from collections import defaultdict
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flypulse_run as p
from test_flypulse_public import group
import report


def key(path):
    return report.FILES[path.as_posix()]


def collect():
    t=defaultdict(list)
    for n,deck in p.decks().items():
        for pair in deck:
            for actions in pair:
                t["events"].append(dict(panel=n,order=sum(q["panel"]==n for q in t["events"]),
                                          changes="p"+"_".join(map(str,actions))))
    for i in range(1,4):
        for a in p.ARMS:
            study=p.path(Path(),i,a)
            if not (report.DATA/study/"replay.json").exists():continue
            first,second=[report.read(study/(s+".json")) for s in ("exam","replay")]
            v=first["proof"]
            assert v==second["proof"] and v["code"]==p.code()
            assert v["seed"]==i and v["arm"]==a
            older=p.r.site(Path(),i,a)
            left,right=[report.read(older/(s+".json"))["proof"] for s in ("fit","replay")]
            assert left==right and left["scripts"]==p.r.codes()
            assert left["endpoint"]==v["parent"] and left["seed"]==i and left["arm"]==a
            t["fits"].append(dict(seed=i,arm=a,parent=v["parent"],code=p.seal(json.dumps(v["code"],sort_keys=True).encode()),
                fromfit=key(older/"fit.json"),verified=key(older/"replay.json"),
                exam=key(study/"exam.json"),replay=key(study/"replay.json"),
                seconds=first["elapsed"],again=second["elapsed"]))
            for n in p.PANELS:
                z=v["trials"][n]
                x,y,_=p.stream(n)
                assert z["panel"]==n and z["ticks"]==len(x)==len(z["profile"]) and z["deck"]==p.seal(x,y)
                if n!="long":
                    ref=left["trials"][n]["arms"]["normal"]
                    assert z["replies"]["base"]["logits"]==ref["hash"]
                    assert z["replies"]["base"]["answers"]=="".join("abcdefx"[q]for q in ref["decisions"])
                for j,(h,r,s) in enumerate(z["profile"]):
                    t["profile"].append(dict(seed=i,arm=a,panel=n,tick=j,h=h,r=r,state=s))
                for u,stats in z["replies"].items():
                    t["trials"].append(dict(seed=i,arm=a,panel=n,condition=u,deck=z["deck"],trace=z["trace"],**stats))
    group(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),900):
            report.output("flypulse_%s_%03d.csv"%(k,j//900+1),rows[j:j+900])
    print("FLYPULSE",len(t["fits"]))


if __name__=="__main__":emit()
