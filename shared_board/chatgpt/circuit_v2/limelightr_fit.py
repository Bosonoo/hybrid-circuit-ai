"""LIMELIGHTR. Matched modifier exposure, crossing clause orders during practice."""
from pathlib import Path
from collections import defaultdict
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import limelightr_cases as task
import limelight_fit as first
from limelight_cell import surface
import verso_fit as previous
from verso_fit import old,source,read,store,digest,signature,sheets,ascii_light,PARENTS,prepare_rows,N

LOCK="685ed324dc5e1c4f170e3f3b301dce9100592dbb0bb5416742f90496c50e0a65"
CODE=("limelightr_fit","limelightr_cases",*first.CODE)


def folder(h,a,i):
    return h/("v2limelightr"+a+str(i))


def config(h,a,i,get=read):
    p=first.folder(h,a,i)
    cfg=first.config(h,a,i,get)
    assert cfg==get(p/"settings.json") and task.seal()==LOCK
    assert get(p/"restart.json")==first.proof(p,get(p/"result.json"))
    return dict(cfg,registered=LOCK,actors=list(task.MODES),conditions=list(task.HOLD),
        parent=digest(p/"restart.json"),code={z:digest(Path(__file__).with_name(z+".py")) for z in CODE},
        course_hash={m:signature(task.train(m)) for m in task.MODES})


def restore(h,a,i,cfg,m):
    assert m in task.HOLD
    if m in ("prior","timely"):
        return first.restore(h,a,i,read(first.folder(h,a,i)/"settings.json"),m)
    return old.restore(folder(h,a,i)/(m if m in task.MODES else "varied"),cfg,"real")


def limits(scores,part):
    old=scores["prior"]
    orig=scores["timely"]
    v=scores["varied"]
    ok=int(v["complete"]>=32 and min(v[k] for k in task.TASKS)>=40 and v["name"]+2>=old["name"])
    delta=v["complete"]-max(orig["complete"],scores["coupled"]["complete"])
    extra=delta>=4 if part in ("new","twins") else (v["complete"]+2>=orig["complete"] if part=="known" else True)
    return ok,int(bool(ok and extra))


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
                bank=net.deposit(surface(eye.x,mode if mode in ("prior","unplug") else "timely"),eye.pieces)
                for k in task.TASKS:
                    z=net.attend(bank,query["name" if mode=="one" else k])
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
        rows={m:first.stats(blocks[m][part]) for m in task.HOLD}
        passed,gain=limits(rows,part)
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
        target0=None
        for m in (task.MODES if i%2 else task.MODES[::-1]):
            page=task.train(m)
            x,y,q,target,release=prepare_rows(writer.pins,page)
            assert len(x)==4096 and torch.isfinite(x).all()
            assert not x[torch.tensor([u["blank"] for u in page])].ne(0.).any()
            assert torch.count_nonzero(target[:,0])==3840
            if target0 is not None:
                assert torch.equal(target,target0) and torch.equal(q,question0)
                assert torch.equal(release,r0) and torch.equal(x[:,:,-1],present)
            target0,question0,r0,present=target,q,release,x[:,:,-1].clone()
            dest=p/m
            dest.mkdir(exist_ok=True)
            if not (dest/"real.json").exists():
                print("train",m,flush=True)
                old.fit(dest,cfg,(surface(x,"timely"),y,q,target,release),"real")
    models={m:restore(h,a,i,cfg,m) for m in task.HOLD}
    readings=examine(writer,light,tiles,models)
    for name in ("prior","timely"):
        prior=read(first.folder(h,a,i)/(name+"_exam.json"))
        assert all(readings[name][v]==oldrows for v,oldrows in prior.items())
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
