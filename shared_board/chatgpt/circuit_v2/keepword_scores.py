"""Private to anonymous KEEPWORD evidence. Recount against the original controls."""
from collections import defaultdict
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import keepword_run as fit
import keepword_totals as totals
from keepword_run import w,KINDS,ARMS,world
from damper_totals import choice
import counterphrase_scores as controls
H=report.DATA


def study(t,i):
    p=Path(f"v2keepword{i}")
    if not (H/p/"replay.json").exists():return
    left=report.read(p/"exam.json")
    right=report.read(p/"replay.json")
    evidence=left["proof"]
    assert right["proof"]==evidence and evidence["files"]==fit.files() and evidence["seed"]==i
    src=evidence["sources"]
    for n,task in (("control","counterphrase"),("damper","damper"),("legacy","penrestr")):
        assert src[n]==w.digest(H/f"v2{task}{i}"/"replay.json")
    earlier=report.read(Path(f"v2counterphrase{i}")/"replay.json")["proof"]
    assert earlier["deck"]==src["prior"] and earlier["input"]==src["input"]
    assert src["deck"]==w.digest(H/p/"scenes.json")
    assert src["practice"]==report.read(Path(f"v2damper{i}")/"exam.json")["proof"]["proofs"]["course"][1]["cues"]
    t["studies"].append(dict(seed=i,**src,**evidence["method"],methods=w.stamp(evidence["files"]),
          first=w.digest(H/p/"exam.json"),second=w.digest(H/p/"replay.json"),
          elapsed=left["seconds"],again=right["seconds"]))
    for j,(r,z)in enumerate(zip(report.read(p/"scenes.json"),world.cases(),strict=True)):
        assert (j,*z[:-1])==tuple(r[k]for k in ("row","lead","j","n","style","y"))
        t["scenes"].append(dict(seed=i,**r))
    buckets=defaultdict(dict)
    for k,a in product(KINDS,ARMS):
        key=dict(seed=i,kind=k,arm=a)
        tag=k+"_"+a
        panel=p/(tag+".json")
        r=report.read(panel)
        assert evidence["runs"][tag]==w.digest(H/panel)
        out=r["held"]
        z=r["training"]
        assert w.digest(H/p/(tag+".f32"))==z["trained"]
        t["fits"].append(dict(**key,**{field:v for field,v in z.items()if field!="steps"},
             record=w.digest(H/panel),gap=max(q["logits"]for q in out.values()),
             diff=sum(q["diff"]for q in out.values()),seconds=left["elapsed"][tag],
             reverse=right["elapsed"][tag]))
        assert len(z["steps"])==512
        for j,(hard,kl,norm)in enumerate(z["steps"],1):
            t["updates"].append(dict(**key,step=j,loss=hard,kl=kl,norm=norm))
        for deck,n in totals.SIZES.items():
            values=[choice(q)for q in out[deck]["outputs"]]
            assert len(values)==n
            for j in range(0,n,128):
                buckets[deck,j][tag]="d"+"".join(map(str,values[j:j+128]))
    for (deck,j),values in buckets.items():
        t["coded"].append(dict(seed=i,deck=deck,offset=j,**values))
    r=totals.references()
    # The original comparator may be getting published in the same snapshot.
    pending=defaultdict(list)
    controls.study(pending,i)
    r["cp"],r["prob"]=pending["pictures"],pending["votes"]
    totals.audit(t,i,r)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for name,data in t.items():
        for j in range(0,len(data),400):
            report.output(f"keepword_{name}_{j//400+1:02d}.csv",data[j:j+400])
    print("KEEPWORD",{k:len(rows)for k,rows in t.items()})


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()
