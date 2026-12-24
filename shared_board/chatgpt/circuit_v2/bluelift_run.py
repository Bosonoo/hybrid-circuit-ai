"""BLUELIFT. One revision of the three source blocks ending in a plateau."""
from pathlib import Path
import math,time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blueleaf_quick import q,Job,p,w,t,qualified
from quickclass import torch
from test_rootpress_public import grade as gradients

ARM=q.SPLIT
FILES=("bluelift_run","blueleaf_quick","quickclass","test_rootpress_public","rootpress_run")


def place(home,i):
    assert i in (1,2,3)
    return home/f"v2bluelift{i}"


def evidence(home,i):
    d=home/f"v2rootpress{i}"
    a,b=d/"exam.json",d/"repeat.json"
    doc=w.read(b)["proof"]
    assert doc==w.read(a)["proof"]and doc["seed"]==i
    for k,h in doc["scripts"].items():assert h==w.digest(Path(__file__).with_name(k+".py"))
    stats,verdict=gradients(doc["rows"],doc["starts"])
    assert verdict==doc["decision"]and stats==doc["stats"]
    return dict(**verdict,receipt=w.digest(b))


def find(loc,step):
    hits=[s for s in loc.glob("record[0-9]*.json")if w.read(s)["step"]==step]
    assert hits
    f=max(hits,key=lambda s:int(s.stem[6:]))
    row=w.read(f)
    assert f.name==f"record{row['window']}.json"and row["eval"]
    return f,row


def anchor(home,i):
    old=p.here(home,i,ARM)
    root=w.read(old/"start.json")["meta"]
    last,_,fail,points=p.timeline(old,root)
    own=evidence(home,i)
    first=evidence(home,1)
    assert fail==3 and last["step"]==own["step"]==points[-1][0]
    assert len(points)>=4 and points[-4][-1]==0 and not(old/"done.json").exists()
    assert w.read(old/"pre.json")==w.read(old/"replayed.json")
    f,r=find(old,points[-4][0])
    assert r["step"]==last["step"]-3000 and r["eval"]["scores"]["nll"]==min(v[1]for v in points[:-3])
    base=dict(step=r["step"],window=r["window"],targets=r["targets"],record=w.digest(f))
    assert first["substantial"]in (0,1)
    kind="rehearsal"if first["substantial"]else "rate"
    program={k:w.digest(Path(__file__).with_name(k+".py"))for k in FILES}
    change=dict(study="bluelift",control=last,base=base,initial=w.stamp(root),program=program,
                choice=kind,seed1=first,diagnostic=own)
    meta=dict(root,revision=change)
    if kind=="rate":
        meta.update(end_rate=root["rate"],cosine="flat")
    else:meta.update(mix=.875)
    return old,root,r,base,meta


def chain(d,meta):
    start=w.read(d/"start.json")
    cfg=w.stamp(meta)
    assert start["meta"]==meta and start["control"]==meta["revision"]["base"]["record"]
    base=meta["revision"]["base"]
    last=dict(base,record=w.digest(d/"start.json"))
    checks=[]
    failed=0
    best=start["dev"]["scores"]["nll"]
    for s in sorted(d.glob("record[0-9]*.json"),key=lambda p:int(p.stem[6:])):
        assert failed<3
        z=w.read(s)
        assert z["config"]==cfg and z["prior"]==last["record"] and z["start"]==last["window"]
        assert z["window"]==int(s.stem[6:])==last["window"]+len(z["history"])
        assert z["targets"]==last["targets"]+sum(v["labels"]for v in z["history"])
        assert z["step"]==last["step"]+sum(v["labels"]>0 for v in z["history"])
        assert z["eval"]["scores"]["labels"]==start["dev"]["scores"]["labels"]
        value=z["eval"]["scores"]["nll"]
        failed=failed+1 if value>best*.998 else 0
        best=min(best,value)
        checks.append([z["step"],value,failed])
        last=dict(step=z["step"],window=z["window"],targets=z["targets"],record=w.digest(s))
    return last,best,failed,checks


def compare(old,step,history,seen):
    _,r=find(old,step)
    assert seen==r["covered"]
    assert len(history)==len(r["history"])
    keys=("window","labels","step","old_labels")
    for v,u in zip(history,r["history"],strict=True):
        assert [v.get(k)for k in keys]==[u.get(k)for k in keys]


class Cooling:
    sample=Job.sample
    def __init__(self):
        self.count=0
        self.top=0
        self.pause=0.


def train(cache,home,i,phase,blocks):
    assert phase in ("pre","block")and 1<=blocks<=60
    qualified(home)
    old,root,r,base,meta=anchor(home,i)
    cool=Cooling()
    heat=[cool.sample(home)]
    d=place(home,i)
    d.mkdir(exist_ok=True)
    net,part,rest=p.base(home,i)
    q.fast.enable()
    source,dev,ret,back=p.material(cache,home,i,ARM)
    assert p.specification(home,i,ARM,rest,back)==root
    opt=torch.optim.Adam(part.parameters(),lr=root["rate"],foreach=False)
    state=p.resume(old,r["window"],root,net,part,opt)
    net.train()
    cfg=w.stamp(meta)
    target=meta["revision"]["control"]["step"]
    end=source.windows
    step0=base["step"]
    pre=d/"pre.json"
    if not(d/"start.json").exists():
        assert phase=="pre"
        score=p.bench(net,dev,home,root)
        assert score["scores"]==r["eval"]["scores"]
        oldproof=p.proof(part,opt,state)
        assert oldproof==r["proof"]
        _,ref=find(old,step0+1000)
        x,y,counts=p.chunks(source,ret,r["window"],step0,25)
        for m,size in enumerate(counts):
            v,state=q.REFERENCE(net,part,opt,state,x[m],y[m],r["window"]+m+1,step0,end,size)
            assert v==ref["history"][m]
            if size:break
        assert size
        state=p.resume(old,r["window"],root,net,part,opt)
        p.note(d/"start.json",dict(meta=meta,proof=oldproof,writer=r["writer"],dev=score,
                                    control=base["record"],first=v))
    last,best,failed,checks=chain(d,meta)
    n,j=last["window"],last["step"]
    if j>step0:state=p.resume(d,n,meta,net,part,opt)
    if phase=="pre" and pre.exists():
        assert w.read(pre)["config"]==cfg
        return
    if phase=="block":
        test=w.read(pre)
        assert test["config"]==cfg and test["previous"]==base["record"]
        if checks:assert w.read(d/"replayed.json")==test
    else:assert j==step0
    if failed==3 or n==end:
        print("BLUELIFT stopped",i,n,j,checks[-3:])
        return
    assert end>n and p.STEP==root["rate"] and p.MIX==root["mix"]and p.FLOOR==root["end_rate"]
    p.FLOOR=meta["end_rate"]
    p.MIX=meta["mix"]
    assert j>50
    runner=q.Engine()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    history=[]
    while n<end and blocks:
        heat.append(cool.sample(home))
        count=min(25,end-n)
        x,y,counts=p.chunks(source,ret,n,j,count)
        for m,size in enumerate(counts):
            v,state=runner.tick(net,part,opt,state,x[m],y[m],n+1,j,end,size)
            n,j=v["window"],v["step"]
            if size and j<=step0+10:v["proof"]=p.proof(part,opt,state)
            history.append(v)
            if size and j==step0+10:
                check=dict(previous=base["record"],config=cfg,rows=history.copy())
                assert sum(row["labels"]>0 for row in history)==10
                if phase=="pre":
                    p.note(pre,check)
                    print("BLUELIFT pre",i,step0,j,meta["revision"]["choice"],flush=True)
                    return
                assert check==test
                proof=d/"replayed.json"
                if not proof.exists():p.note(proof,check)
                assert w.read(proof)==check
                print("BLUELIFT identical",i,step0,j,flush=True)
            if n%100==0:print("BLUELIFT",i,n,j,round(v.get("loss",0),5),heat[-1],round(time.monotonic()-start,1),flush=True)
            if n==end or (size and j%p.BLOCK==0):
                assert phase=="block"
                runtime=time.monotonic()-start
                coverage=sum(source.summary(n*p.SPAN))
                if j<=target:compare(old,j,history,coverage)
                report=p.bench(net,dev,home,meta)
                value=report["scores"]["nll"]
                failed=failed+1 if value>best*.998 else 0
                best=min(best,value)
                checks.append([j,value,failed])
                last=p.record(d,meta,net,part,opt,state,n,j,last,history,runtime,heat+[cool.sample(home)],report,coverage)
                assert (last,best,failed,checks)==chain(d,meta)
                print("BLUELIFT guided",i,n,j,value,coverage,failed,flush=True)
                if n==end:
                    assert coverage==back["plan"]["summary"]["visits"] and last["targets"]==meta["targets"]
                    p.note(d/"done.json",dict(last=last,covered=coverage,history=checks))
                    return
                if failed==3:return
                blocks-=1
                history=[]
                heat=[heat[-1]]
                start=time.monotonic()
                if not blocks:return


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)in (5,6)
    train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5])if len(sys.argv)>5 else 1)
