"""LIMELIGHT. Fit only new page conductances against exactly matched practice schedules."""
from pathlib import Path
from collections import defaultdict
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import limelight_cases as task
import limelight_cell as wire
import verso_fit as previous
from verso_fit import old,source,read,store,digest,signature,sheets,ascii_light,PARENTS,prepare_rows,N

LOCK="4c0b9e56cecb3d27f58a756ad3fe3dc75f6e962bce342ca8582332f05dfee6b7"
CODE=("limelight_fit","limelight_cases","limelight_cell","verso_fit","verso_cases",
      "inset_fit","inset_cell","insetr_fit","inset_cases","recto_cases","foreleaf_run",
      "marginalia_cell","captioner_run","book_train")


def folder(h,a,i):
    return h/("v2limelight"+a+str(i))


def source_path(h,a,i):
    return previous.folder(h,a,i,"open")


def config(h,a,i,get=read):
    p=source_path(h,a,i)
    cfg=previous.config(h,a,i,"open",get)
    assert cfg==get(p/"settings.json")
    assert get(p/"restart.json")["result"]==digest(p/"result.json")
    assert task.seal()==LOCK
    assert cfg["weights"]==15956 and cfg["steps"]==768
    return dict(cfg,registered=LOCK,actors=list(task.MODES),conditions=list(task.HOLD),
        parent=digest(p/"restart.json"),version=digest(p/"real.json"),retention=wire.KEEP,
        lag=wire.SHIFT,code={z:digest(Path(__file__).with_name(z+".py")) for z in CODE},
        exposed=task.COUNT*12,order=signature(old.schedule(i)))


def restore(h,a,i,cfg,mode):
    assert mode in task.HOLD
    if mode=="prior":
        parent=source_path(h,a,i)
        return previous.restore(parent,read(parent/"settings.json"),"real")
    p=folder(h,a,i)/("timely" if mode in ("unplug","advance") else mode)
    return old.restore(p,cfg,"real")


def stats(rows):
    d={(v["j"],v["side"],v["what"]):v for v in rows}
    assert len(d)==len(rows)==384
    def allpairs(keys,field):
        return sum(all(d[j,side,k][field] for side in (0,1) for k in keys) for j in range(48))
    result={k:allpairs((k,),"spelling") for k in task.TASKS}
    result.update(complete=allpairs(task.TASKS,"spelling"),attention=allpairs(task.TASKS,"strongest"),
        enabled=allpairs(task.TASKS,"reader_on"),usable=allpairs(task.TASKS,"stopped"),
        role_pair=allpairs(("item","place"),"spelling"),
        spelling=sum(x["spelling"] for x in rows),rendered=sum(x["rendered"] for x in rows))
    return result


@torch.no_grad()
def examine(writer,lights,tiles,models):
    data={m:defaultdict(list) for m in models}
    for part in task.SETS:
        items=task.challenge(part)
        for idx in range(0,len(items),N):
            rows=items[idx:idx+N]
            pages=[x["page"] for x in rows]
            display=source.Display(lights,tiles,0,[pages,pages])
            sight=[display.read("own",j) for j in range(N)]
            eye=sheets([writer.pins.encode(line) for line in sight])
            query={k:sheets([writer.pins.encode(ascii_light(x["questions"][k])) for x in rows]).x
                   for k in task.TASKS}
            for mode,net in models.items():
                bank=net.deposit(wire.surface(eye.x,mode),eye.pieces)
                for k in task.TASKS:
                    z=net.attend(bank,query[k])
                    vocab=net.currents(z)[0]
                    for j,x in enumerate(rows):
                        result=previous.task.examine(z,x["page"],sight[j],j,x[k],x["name"],
                                               writer.pins,eye,vocab)
                        data[mode][part].append(dict(j=x["j"],side=x["side"],what=k,**result,
                              rendered=display.info["own",j]["exact"],input=signature(x)))
    return {m:dict(v) for m,v in data.items()}


def summary(blocks):
    panels={}
    for part in task.SETS:
        rows={m:stats(blocks[m][part]) for m in task.HOLD}
        passed,gain=wire.limits(rows)
        panels[part]=dict(scores=rows,gate=passed,advantage=gain)
    return panels


def proof(p,doc):
    return dict(parent=digest(p/"result.json"),source=doc["settings"],
        exams={m:digest(p/(m+"_exam.json")) for m in task.HOLD},
        passed=int(all(t["gate"] for t in doc["tests"].values())),
        advantage=int(all(t["advantage"] for t in doc["tests"].values())))


def put(p,doc,restart):
    if not restart and not p.exists():
        store(p,doc)
    assert read(p)==doc


def run(h,a,i,k,restart):
    assert k=="open"
    t=time.monotonic()
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    put(p/"settings.json",cfg,restart)
    writer,light,tiles=previous.world(h,a,i,k)
    if not restart:
        x,y,q,target,release=prepare_rows(writer.pins,task.train())
        assert len(x)==4096 and torch.isfinite(x).all()
        assert not x[torch.tensor([u["blank"] for u in task.train()])].ne(0.).any()
        assert torch.count_nonzero(target[:,0])==3840
        for m in (task.MODES if i%2 else task.MODES[::-1]):
            dest=p/m
            dest.mkdir(exist_ok=True)
            if not (dest/"real.json").exists():
                print("train",m,flush=True)
                old.fit(dest,cfg,(wire.surface(x,m),y,q,target,release),"real")
    models={m:restore(h,a,i,cfg,m) for m in task.HOLD}
    readings=examine(writer,light,tiles,models)
    for m,rows in readings.items():
        put(p/(m+"_exam.json"),rows,restart)
    doc=dict(settings=signature(cfg),tests=summary(readings),observations=signature(readings),
             fits={m:digest(p/m/"real.json") for m in task.MODES})
    put(p/"result.json",doc,restart)
    if restart:
        put(p/"restart.json",proof(p,doc),False)
    print(a,i,restart,round(time.monotonic()-t,2),
       [[z["scores"][m]["complete"] for m in task.HOLD] for z in doc["tests"].values()],flush=True)


if __name__=="__main__":
    run(**previous.args())
