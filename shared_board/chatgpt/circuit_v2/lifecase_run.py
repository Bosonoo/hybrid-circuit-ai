"""LIFECASE. Build from a validated actor, replay in isolation, grade in a third process.

Simulator only. The actor pack never includes a visit, a stored input, a
reference answer or drawing, or a previous user's personal experience.
"""
import sys
from pathlib import Path
from shutil import disk_usage
import time
import os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lifecase_cell as l
import samewindow_run as sw
import airlock_run as air
from samewindow_run import stamp,digest,read,store,snap,Room
from book_train import atomic

MODES={"samewindow":sw,"airlock":air}
FIRST=(0,4,8,12)


def folder(h,a,i):
    return h/("v2lifecase"+a+str(i))


def stages():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
        sorted(set(air.FILES+("lifecase_cell","lifecase_run")))}


def cradle(path):
    return path/"actor.npz",path/"font.npy"


def sample(actor,atlas,i):
    records=[]
    for j,line in enumerate(("Look at the words.","A brass jar over the water.","Listen for a bell.")):
        s=actor.birth()
        w=Room(atlas,sw.c.spec(i,4*j))
        samples=[]
        for k in range(sw.c.PRE+5):
            if k==sw.c.PRE:w.announce(line)
            r,s=actor.tick(w.frame(),s)
            if k<sw.c.PRE:assert not np.any(r.accepted)
            w.apply(r.accepted,r.withdraw)
            samples.append((r.drive,r.accepted,bool(r.withdraw),float(r.confidence)))
        assert s.ticks==w.time
        for cut in (0,1):
            # Branch into the original view and an unavailable view.
            t,info=snap.unpack(snap.pack((s,w.recall())))
            world=Room.restore(atlas,info)
            assert snap.identity(t,world)==snap.identity(s,w)
            frame=world.frame().copy()
            if cut:frame[90:94]=0
            cmd,u=actor.tick(frame,t)
            samples.append((cmd.drive,cmd.accepted,bool(cmd.withdraw),float(cmd.confidence)))
            records.append(snap.stamp(snap.pack((samples,u))))
    return records


def derived(actor):
    d=actor.hand.desk
    return {k:l.flat(v)for k,v in dict(grid=d.net.ions,
        pieces=d.net.writer.pins.words).items()}


def check_orig(actor,atlas,i):
    sw.check(actor,atlas,i)
    return dict(cases=sample(actor,atlas,i),derived=l.fingerprint(derived(actor)))


def build(h,a,i,p):
    cfg,args=sw.configuration(h,a,i)
    original,atlas=sw.build(h,a,i,args)
    alpha=(h/"v2books/edition1/alphabet.json").read_bytes()
    data=l.gather(original.hand,original.revoke,a,alpha)
    record=check_orig(original,atlas,i)
    assert not any(k.startswith("preserved.")for k in data)
    assert all(type(v)==np.ndarray for v in data.values())
    p.mkdir(exist_ok=True)
    path,font=cradle(p)
    if not path.exists():atomic(path,lambda x:l.write(x,data))
    def draw(x):
        with x.open("xb")as f:np.save(f,atlas,allow_pickle=False)
    if not font.exists():atomic(font,draw)
    assert np.array_equal(atlas,np.load(font,allow_pickle=False))
    mark=digest(path)
    raw=l.tensors(path,mark)
    assert set(raw)==set(data)
    for k,x in raw.items():
        y=data[k]
        assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
    try:
        l.tensors(path,"0"*64)
    except ValueError as error:
        assert str(error)=="digest"
    else:
        raise AssertionError("corrupt proof accepted")
    key=l.construct(raw)
    new=l.Visitor(*key)
    assert check_orig(new,atlas,i)==record
    meta=dict(actor=a,seed=i,source=stamp(cfg),alphabet=l.ALPHABET,
        checkpoint=mark,font=digest(font),size=path.stat().st_size,arrays=len(data),
        fvalues=sum(int(v.size) for v in data.values()if v.dtype.kind=="f"),
        content=l.fingerprint(data),files=stages(),control=record,torch=str(torch.__version__))
    store(p/"settings.json",meta)
    print("actor",a,i,len(data),meta["fvalues"],meta["size"],mark[:12],flush=True)


def restrict(h,p):
    # Regression tripwire on Python open, not a security sandbox.
    root=os.path.normcase(os.fspath(h))
    prefix=os.path.normcase(os.fspath(p))
    def hook(event,args):
        if event!="open":return
        v=args[0]
        if isinstance(v,int):return
        name=os.path.normcase(os.path.realpath(os.fsdecode(v)))
        if name.startswith(root+os.sep) and not name.startswith(prefix+os.sep):
            raise PermissionError("old fit or other experiment requested")
    sys.addaudithook(hook)
    try:
        (h/"v2books/edition1/alphabet.json").open("rb").close()
    except PermissionError:
        return
    raise AssertionError("restriction missing")


def recover(h,a,i,p,mode):
    restrict(h,p)
    cfg=read(p/"settings.json")
    assert cfg["actor"]==a and cfg["seed"]==i and cfg["files"]==stages()
    assert cfg["torch"]==str(torch.__version__)
    path,font=cradle(p)
    actor=l.load(path,cfg["checkpoint"],mode)
    assert digest(font)==cfg["font"]
    atlas=np.load(font,allow_pickle=False)
    assert check_orig(l.Visitor(actor.hand,actor.revoke),atlas,i)==cfg["control"]
    if mode=="airlock":air.check(actor,atlas,i)
    return actor,atlas,dict(seal=stamp(cfg),mode=mode)


def compare(h,a,i,p,mode,number):
    m=MODES[mode]
    q=p/mode
    parent=m.folder(h,a,i)
    assert (parent/"restart.json").is_file()
    cfg=read(p/"settings.json")
    record=dict(seal=stamp(cfg),mode=mode)
    ver=read(parent/"settings.json")
    assert ver["actor"]==a and ver["seed"]==i
    rows=[]
    for j in (FIRST if number==4 else range(16)):
        now=sw.file(q,j)
        before=sw.file(parent,j)
        x,y=read(now),read(before)
        assert x["settings"]==stamp(record) and y["settings"]==stamp(ver)
        assert x["score"]==y["score"] and x["score"]["summary"]["j"]==j
        assert bool(x["snapshot"])==bool(y["snapshot"])==bool(x["verified"])==bool(y["verified"])
        if x["verified"]:
            values=[]
            for directory,item in ((q,x),(parent,y)):
                z=sw.witness(directory,j)
                assert digest(z)==item["snapshot"]
                obs=snap.read(z)
                assert snap.stamp(obs)==item["verified"]
                seal,*info=snap.unpack(obs)
                assert seal==item["settings"]
                values.append(snap.stamp(snap.pack(tuple(info))))
            assert values[0]==values[1]
        rows.append(dict(j=j,base=digest(before),current=digest(now),
                         scores=stamp(x["score"]),saved=int(bool(x["verified"]))))
    proof=read(q/("replay%d.json"%number))
    assert proof==dict(record=record,checks=[z["current"]for z in rows])
    store(q/("compared%d.json"%number),dict(proof=stamp(proof),rows=rows))
    print("identical",mode,a,i,len(rows),sum(z["saved"]for z in rows),flush=True)


@torch.no_grad()
def run(h,a,i,mode,phase):
    assert sys.flags.isolated and not sys.flags.optimize and mode in MODES
    assert phase in ("build","fresh4","fresh16","replay4","replay16","compare4","compare16")
    assert a in l.FAMILIES and i in (1,2,3)
    assert disk_usage(h).free>14*2**30 and not os.getenv("PYTHONOPTIMIZE")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=folder(h,a,i)
    assert p.resolve()==p
    if phase=="build":
        assert mode=="samewindow"
        return build(h,a,i,p)
    number=4 if phase.endswith("4")else 16
    if phase.startswith("compare"):return compare(h,a,i,p,mode,number)
    q=p/mode
    if number==16:assert (q/"compared4.json").is_file()
    m=MODES[mode]
    actor,atlas,cfg=recover(h,a,i,p,mode)
    q.mkdir(exist_ok=True)
    again=phase.startswith("replay")
    cases=FIRST if number==4 else tuple(range(16))
    for j in (reversed(cases) if again else cases):
        assert disk_usage(h).free>12*2**30
        dest=sw.file(q,j)
        if dest.is_file() and not again:continue
        t=time.monotonic()
        obj=m.one(q,cfg,actor,atlas,i,j,again)
        store(dest,obj)
        print(mode,a,i,phase,j,obj["score"]["summary"]["ticks"],round(time.monotonic()-t,1),flush=True)
    if again:
        store(q/("replay%d.json"%number),
              dict(record=cfg,checks=[digest(sw.file(q,j))for j in cases]))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5])
