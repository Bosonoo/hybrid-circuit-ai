"""GATEHOUSE on AIRLOCK. Exactly one updated contact, identical examiner and release tests."""
import sys
from pathlib import Path
import time
import numpy as np
import torch
from shutil import disk_usage
sys.path.insert(0,str(Path(__file__).resolve().parent))
import gatehouse_run as fit
from gatehouse_run import l,c,base,weights,digest,read,keep,atomic
import airlock_run as old
from airlock_run import stamp,collect,file,witness,pc,KEYS


def folder(h,a,i):
    return h/("v2gatehousevisit"+a+str(i))


def configuration(h,a,i,get=read):
    pack=base.folder(h,a,i)
    course=fit.folder(h,a,i)
    before=old.folder(h,a,i)
    cfg=get(pack/"settings.json")
    assert cfg["files"]==base.stages()
    assert get(before/"restart.json")["main"]==digest(before/"result.json")
    seal=digest(course/"settings.json")
    assert get(course/"restart.json")==dict(result=digest(course/"result.json"),setup=seal)
    assert get(course/"settings.json")["inputs"]==cfg["checkpoint"]
    lesson=get(course/"fit.json")["arms"]["lesson"]
    return dict(actor=a,seed=i,source=digest(before/"result.json"),earlier=cfg["checkpoint"],
                optics=cfg["font"],practice=seal,fit=digest(course/"fit.json"),contact=lesson["after"],
                prior=lesson["before"],code=digest(Path(__file__)),software=cfg["torch"]),cfg


def archive(h,a,i,p,cfg):
    path,font=base.cradle(base.folder(h,a,i))
    file0,font0=base.cradle(p)
    assert digest(font)==cfg["optics"]
    data=l.tensors(path,cfg["earlier"])
    original=l.Visitor(*l.construct(data))
    assert weights(original.hand.desk.wire)==cfg["prior"]
    lesson=fit.restore(fit.folder(h,a,i),cfg["practice"])["lesson"]
    assert weights(lesson)==cfg["contact"]!=cfg["prior"]
    revised={**data}
    for k,v in lesson.state_dict().items():
        new=l.flat(v)
        address="wire."+k
        assert data[address].shape==new.shape and data[address].dtype==new.dtype
        revised[address]=new
    assert {k for k in revised if revised[k]is not data[k]}=={k for k in data if k.startswith("wire.")}
    assert sum(z.size for k,z in revised.items()if k.startswith("wire."))==fit.cell.SIZE
    if not file0.exists():atomic(file0,lambda q:l.write(q,revised))
    assert l.fingerprint(l.tensors(file0,digest(file0)))==l.fingerprint(revised)
    if not font0.exists():
        def render(q):
            with q.open("xb")as f:f.write(font.read_bytes())
        atomic(font0,render)
    assert digest(font0)==cfg["optics"]
    check=l.load(file0,digest(file0),"airlock")
    assert weights(check.hand.desk.wire)==cfg["contact"]
    return dict(content=l.fingerprint(revised),actor=digest(file0),setup=stamp(cfg),size=file0.stat().st_size)


@torch.no_grad()
def run(h,a,i,phase):
    assert phase in ("build","pilot","run","replay")
    assert sys.flags.isolated and not sys.flags.optimize and a in l.FAMILIES and i in (1,2,3)
    assert disk_usage(h).free>15*2**30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=folder(h,a,i)
    if phase=="build":
        cfg,_=configuration(h,a,i)
        assert cfg["software"]==str(torch.__version__)
        p.mkdir(exist_ok=True)
        keep(p/"settings.json",cfg)
        record=archive(h,a,i,p,cfg)
        keep(p/"pack.json",record)
        print("GATEHOUSE archive",a,i,record["size"],record["actor"][:16])
        return
    base.restrict(h,p)
    cfg=read(p/"settings.json")
    assert cfg["software"]==str(torch.__version__) and cfg["code"]==digest(Path(__file__))
    seal=stamp(cfg)
    mark=read(p/"pack.json")
    assert mark["setup"]==seal
    path,font=base.cradle(p)
    assert digest(font)==cfg["optics"]
    actor=l.load(path,mark["actor"],"airlock")
    assert weights(actor.hand.desk.wire)==cfg["contact"]
    atlas=np.load(font,allow_pickle=False)
    old.check(actor,atlas,i)
    again=phase=="replay"
    if again:assert (p/"result.json").is_file()
    cases=base.FIRST if phase=="pilot"else (reversed(range(16)) if again else range(16))
    for j in cases:
        assert disk_usage(h).free>=12*2**30
        loc=file(p,j)
        if loc.exists() and not again:continue
        t=time.monotonic()
        obs=old.one(p,cfg,actor,atlas,i,j,again)
        keep(loc,obs)
        summary=obs["score"]["summary"]
        print("GATEHOUSE",a,i,phase,j,summary["ticks"],summary["correct"],
              summary["unsafe"],round(time.monotonic()-t,1),flush=True)
    assert weights(actor.hand.desk.wire)==cfg["contact"]
    found,res=collect(p,seal)
    if phase!="pilot":
        assert len(found)==16
        keep(p/"result.json",res)
        if again:keep(p/"restart.json",dict(main=digest(p/"result.json"),seal=stamp(res)))
        print(res["groups"],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
