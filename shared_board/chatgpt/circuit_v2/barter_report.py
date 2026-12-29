"""BARTER. Verify complete paired replays and release only numerical measurements."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_run as trial
import barter_counts as c
from barter_run import fit,exam,pin,sha,verify,setup,room,look,which
from worksheet_counts import tidy,outcome
from report import output


def learned(h,i,a,model):
    d=fit.workspace(h,i,a)
    initial=verify(d/"check.json")
    cfg=initial["cfg"]
    assert cfg["training"]==fit.code() and cfg["source"]==fit.source(h,i)
    assert pin(cfg)==model["training"]and cfg["parent"]==model["original"]
    assert cfg["adjust"]==fit.ADJUST and cfg["weights"]==list(fit.teach.MIX)
    a0,a1=[fit.read_phase(d,p,cfg)for p in ("pre","fit")]
    assert a0["tape"]==a1["tape"][:110]and a0["check"]==a1["check"]==pin(initial)
    assert a0["engine"]==a1["engine"]==fit.device.GPU
    assert model["model"]==a1["author"] and model["fit"]==a1["mark"]["file"]
    steps=[]
    for s in a1["tape"]:
        values={k:s[k]for k in ("sample","pieces","correct","live","ticks","starts","began","raw","sources",
                     "disagreed",*c.PARTS,*("hit_"+k for k in c.PARTS))}
        for k in ("grad","cost","size","first","aux","delta"):values[k]=round(s[k]*1.e9)
        for tag in ("terms","norms"):
            for n,v in enumerate(s[tag]):values[f"{tag}{n}"]=round(v*1.e9)
        for k in ("gradients","model","optim","basis"):values[k]=s.get(k,"none")
        steps.append(dict(seed=i,arm=a,step=s["j"],**values,proof=pin(s)))
    assert initial["parity"]["neutral"]and initial["parity"]["causal"]==(a!="serial")
    m=dict(seed=i,arm=a,source=pin(cfg),input=cfg["source"]["parent"],parent=model["original"],
         basis=cfg["basis"],site=cfg["site"],rank=cfg["rank"],tuned=cfg["adjust"],extra=cfg["extra"],
         total=cfg["total"],course=cfg["source"]["course"],cache=cfg["checkpoint"],
         final=model["fit"],prior=cfg["pack"],model=model["model"],training=cfg["training"],
         start=cfg["first"],pre=a0["mark"]["file"],replay=a1["replayed"],
         calibration=initial["parity"]["correct"],steps=pin(steps),
         warm=max(a0["warm"],a1["warm"]),peak=max(a0["peak"],a1["peak"]),
         pre_ms=round(a0["seconds"]*1000),fit_ms=round(a1["seconds"]*1000))
    return m,steps


def gather(h,i,a):
    dest=room(h,i,a)
    cfg=verify(dest/"model.json")
    assert cfg["deck"]==exam.audit()==c.TARGET
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["runner"]==sha(Path(trial.__file__))
    assert cfg["engine"]==fit.device.CPU and cfg["interface"]==sha(Path(trial.t.__file__))
    visits=[]
    answers=[]
    index={}
    for u in exam.all_cases():
        rec,copy=[look(dest,cfg,u,stage)for stage in ("exam","repeat")]
        assert rec["proof"]==copy["proof"]and rec["digest"]==copy["digest"]
        data=rec["proof"]["data"]
        identity=dict(zip(c.KEYS,which(u),strict=True))
        tag=dict(seed=i,arm=a,**identity)
        entries=[]
        for kind,q,goal in zip(c.ACT,u["questions"],u["answers"],strict=True):
            y=data["log"][kind]
            entry=dict(**tag,kind=kind,request=pin(q),symbol=pin(tidy(y["text"])),target=pin(tidy(goal)),
                 before=y["before"]or"none",after=y["after"],pieces=len(y["ids"]),bad=y["bad"],
                 raw=int(y["attempt"][0]!=3),sent=int(y["ids"][0]!=3),ended=int(y["ended"]),
                 base=pin(y["solo"][0]),initial=pin(y["ids"][0]),proposal=pin(y["attempt"][0]),
                 channel=y["routes"][0],gate=round(1.e6*y["quiet"]),stamp=pin(y))
            entry["ok"]=outcome(entry)
            entries.append(entry)
        visits.append(dict(**tag,case=pin(u),saved=data["saved"],exam=rec["digest"],repeat=copy["digest"],
                     items=pin(entries),author=cfg["model"],ms=round(1000*rec["seconds"]),again=round(1000*copy["seconds"])))
        index["/".join(map(str,which(u)))]=rec["digest"]
        answers.extend(entries)
    assert verify(dest/"exam.json")==verify(dest/"repeat.json")==index
    model=dict(seed=i,arm=a,author=cfg["model"],parent=cfg["original"],deck=cfg["deck"],source=pin(cfg),
            version=cfg["runner"],pack=cfg["fit"],training=cfg["training"],visits=pin(visits),items=pin(answers),
            exam=pin(index),repeat=pin(index))
    return model,visits,answers,cfg


def export(h,plans):
    data={k:[]for k in c.RAW}
    for s in plans:
        first,name=s.split("/")
        i=int(first)
        model,visits,entries,cfg=gather(h,i,name)
        data["origin"].append(model)
        data["visits"].extend(visits)
        data["items"].extend(entries)
        if name!=c.BASE:
            meta,steps=learned(h,i,name,cfg)
            data["learning"].append(meta)
            data["steps"].extend(steps)
    assert data["origin"]and data["learning"]
    assert all(r in data["origin"]for r in c.rows("origin","barter"))
    data.update(c.aggregate(**data))
    for k,v in data.items():
        for j in range(0,len(v),480):output(f"barter_{k}_{1+j//480:03d}.csv",v[j:j+480])
        assert list(c.rows(k,"barter"))==v,k
    c.verify()


if __name__=="__main__":
    setup()
    export(Path(sys.argv[1]),sys.argv[2:])
