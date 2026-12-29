"""FRESNEL. Persist scores and safe identifiers. No messages or weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fresnel_run import folder,inspect,setup,sha,ARMS
import fresnel_counts as checks
from fresnel_counts import KEYS,masks,pin,rows
from report import output


def flatten(i,k,part):
    f,c,w=KEYS[k]
    for a in ARMS:
        y=part["y"][a]
        yield dict(seed=i,arm=a,frame=f,view=c,kind=w,messages=part["messages"],
            readout=pin(y),signals=pin(part["signals"]),**masks(y),
            **{f"p{n}_{r}_{l}":s for n,col in enumerate(y)
               for r,entry in enumerate(col)for l,s in enumerate(entry)})


def export(h,i):
    d=folder(h,i)
    x,y,parts=inspect(h,i)
    cfg=x["cfg"]
    keys=[dict(seed=i,arm=a,**cfg["models"][a])for a in ARMS]
    results=[v for k,p in enumerate(parts)for v in flatten(i,k,p)]
    assert ARMS==checks.ARMS
    summary=dict(seed=i,code=pin(cfg),deck=cfg["deck"],exam=sha(d/"exam.json"),
               repeat=sha(d/"repeat.json"),stamp=x["stamp"],package=cfg["package"],
               basis=cfg["basis"],actor=cfg["actor"],engine=cfg["engine"],models=pin(keys),
               items=pin(results),exam_ms=x["ms"],repeat_ms=y["ms"],queries=len(parts)*96,
               pieces=sum(q["pieces"]for q in parts),padded=sum(q["padded"]for q in parts))
    return dict(runs=[summary],models=keys,items=results)


def report(h):
    values={k:[]for k in checks.RAW}
    for i in (1,2,3):
        if not (h/"v2fresnel29"/str(i)/"repeat.json").exists():continue
        for key,t in export(h,i).items():values[key].extend(t)
    values.update(checks.total(values))
    for key,t in values.items():
        size=128 if key=="items"else 1024
        for j in range(0,len(t),size):
            output(f"fresnel_{key}_{j//size+1:03d}.csv",t[j:j+size])
        assert t==list(rows(key,"fresnel"))
    checks.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
