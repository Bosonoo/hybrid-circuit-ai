"""WHETSTONE. Verify receipts, recompute scores and publish only selected counts and hashes."""
from collections import defaultdict
import math
import random
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import report
from foreshadow_data import raw,mark
import foreshadow_grade as g
import whetstone_grade as new
import whetstone_totals as totals

ROOT=report.DATA.resolve()
HERE=Path(__file__).resolve().parent
FORM=tuple((f,d,k)for f in g.DIRECT for d in range(4)for k in range(2))
PLANS=FORM+(("retained",0,0),("retained",0,1))+tuple(("later",q,k)for q in range(4)for k in range(3))


def read(p):return report.read(p.relative_to(ROOT))
def digest(p):return mark(p.read_bytes())
def seal(x):return mark(raw(x))


def practice(t,p,i,mode,author,lesson):
    name="smoke"if mode=="tiny"else "collect"
    h=p/(name+".json")
    if not h.exists():return None
    data=read(h)
    x=data["proof"]
    cfg=x["config"]
    which=2 if mode=="tiny"else 128
    rng=random.Random(17106749)
    picks=[64*j+8*k+n for j in range(16)for k,n in enumerate(rng.sample(range(8),8))]
    assert cfg["picks"]==picks and cfg["seed"]==i and cfg["device"]=="cpu"
    assert cfg["receipt"]==digest(author/"loaded.json")and cfg["author"]==read(author/"loaded.json")["identity"]
    assert cfg["study"]==digest(lesson/"deck.json") and cfg["data"]==read(lesson/"deck.json")["payload"]["dialogue.i16"]
    assert cfg["code"]=={z:digest(HERE/(z+".py"))for z in cfg["code"]}
    assert len(x["files"])==which and x["worst"]<2e-5
    for j in range(which):
        w="batch%03d"%j
        assert digest(p/(w+".npz"))==x["files"][w]
        t["batches"].append(dict(seed=i,mode=mode,pos=j,source=picks[j],batch=x["files"][w]))
    a=x["audit"]
    assert a["changes"]==0 and a["serial"]<=.003 and a["activity"]<=.001 and a["markers"]>0
    t["source"].append(dict(seed=i,mode=mode,version=cfg["torch"],author=cfg["author"],loaded=cfg["receipt"],
        deck=cfg["study"],data=cfg["data"],code=seal(cfg["code"]),collect=digest(h),
        periods=which,columns=len(x["columns"]),alphabet=seal(x["columns"]),pieces=x["count"],replies=x["turns"],
        params=x["params"],worst=x["worst"],seconds=data["seconds"],setup=data["setup"],**a))
    return x,digest(h)


def training(t,p,key,source):
    x,origin=source
    a=key["arm"]
    i=key["seed"]
    mode=key["mode"]
    d=p/(mode+"_"+a)
    first=read(d/"pre.json")
    last=read(d/"fit.json")
    pre,end=first["proof"],last["proof"]
    s=pre["spec"]
    assert end["spec"]==s and end["pre"]==digest(d/"pre.json")
    assert s["seed"]==i and s["mode"]==mode and s["device"]=="cpu"and s["arm"]==a
    assert s["collect"]==origin and s["author"]==x["config"]["author"]
    assert s["params"]==x["params"] and s["init"]==x["audit"]["initial"]
    assert pre["checkpoint"]==digest(d/"two.pt") and end["trained"]==digest(d/"extra.f32")!=s["init"]
    assert s["source"]==digest(HERE/"whetstone_train.py")
    assert s["epochs"]==8 and s["rate"]==.006 and s["batch"]==512
    assert pre["witness"]==end["updates"][0]and end["updates"][-1]["mass"]==end["trained"]
    updates=pre["updates"]+end["updates"]
    assert len(pre["updates"])==2 and len(updates)==8
    for j,z in enumerate(updates,1):
        assert z["epoch"]==j and z["n"]==x["count"]
        losses=z["values"]
        assert z["steps"]==len(losses)==math.ceil(z["n"]/512)
        assert all(math.isfinite(y)for y in losses)
        total=sum(512*loss for loss in losses[:-1])+losses[-1]*(z["n"]-(len(losses)-1)*512)
        assert abs(total/z["n"]-z["loss"])<1e-9
        t["epochs"].append(dict(**key,epoch=j,n=z["n"],steps=len(losses),first=losses[0],last=losses[-1],
                    loss=z["loss"],mass=z["mass"],trace=seal(losses),verified_restart=int(j==3)))
        for k,v in enumerate(losses):
            t["steps"].append(dict(**key,epoch=j,batch=k,loss=v))
    (u,v,o),(x1,y1,o1)=updates[0]["gradients"]
    assert u==v==0. and min(o,x1,y1,o1)>0
    t["fits"].append(dict(**key,params=s["params"],initial=s["init"],trained=end["trained"],author=s["author"],
             collection=s["collect"],rate=s["rate"],order=s["order"],size=s["batch"],permutation=s["permutation"],
             before=end["pre"],checkpoint=pre["checkpoint"],witness=seal(pre["witness"]),fit=digest(d/"fit.json"),
             program=s["source"],start=updates[0]["loss"],last=updates[-1]["loss"],ear1=u,proposal1=v,read1=o,
             ear2=x1,proposal2=y1,read2=o1,elapsed=first["elapsed"]+last["elapsed"],setup=first["setup"]+last["setup"]))
    return end["trained"],digest(d/"fit.json")


def evaluate(t,folder,author,lesson,book,tok,views,key,base,params):
    path=folder/("full_cuda_"+key["arm"])
    dev="cuda"
    primary=read(path/"exam.json")
    repeat=read(path/"replay.json")
    z=primary["proof"]
    x,origin=base
    assert z==repeat["proof"] and z["seed"]==key["seed"]and z["arm"]==key["arm"]
    assert z["device"]==dev and z["learn"]=="cpu"and z["mode"]=="full"
    assert z["author"]==x["config"]["author"] and z["collect"]==origin and z["columns"]==28581
    assert z["projection"]==params[0] and z["fit"]==params[1] and z["params"]==x["params"]
    assert z["reader"]==digest(HERE/"whetstone_exam.py") and len(z["items"])==len(PLANS)
    assert z["earlier"]==digest(lesson/"branches.json") and z["trials"]==digest(book/"queries.json")
    mask=read(book/"queries.json")["legal"]
    monitor=key["arm"]in totals.EFFECT
    assert monitor==(z["twins"]>0)
    for step in PLANS:
        form,d,k=step
        name="%s_%d_%d.json"%step
        v=read(path/name)
        val=digest(path/name)
        assert z["items"][name]==val
        before=read(author/name)
        def choices(x):
            return {k:(v["ids"],v["bad"])for k,v in x.items()
                    if isinstance(v,dict)and "ids"in v and k not in ("copy","swap","zero","transfer","sham")}
        x1,x0=choices(v),choices(before)
        assert x1.keys()==x0.keys()
        for task in x0:
            hits=sum(u==b for u,b in zip(x1[task][0],x0[task][0],strict=True))
            # Tapes may use different tail padding. Compare real pieces, including terminal.
            real=lambda row:[i for i in row if i!=-1]
            count=v.get("n",12)
            match=sum(real(a)==real(b)for a,b in zip(x1[task][0][:count],x0[task][0][:count],strict=True))
            block=sum(a==b for a,b in zip(x1[task][1][:count],x0[task][1][:count],strict=True))
            t["match"].append(dict(**key,form=form,d=d,part=k,task=task,n=count,pieces=match,
                   masking=block,padded=hits,width=len(x1[task][0]),local=seal(x1[task]),prior=seal(x0[task])))
        t["proofs"].append(dict(**key,form=form,d=d,part=k,source=val,remote=digest(author/name),
             before=v.get("lead",""),other=v.get("donor",""),start=v.get("story",v.get("0"))["start"],
             end=v.get("story",v.get("0"))["end"]))
        if form=="retained":g.old(t,key,tok,mask,step,v)
        elif form=="later":g.later(t,key,tok,mask,step,v,views)
        else:new.direct(t,key,tok,mask,step,v,views)
    t["exam"].append(dict(**key,learn=z["learn"],device=z["device"],params=z["params"],author=z["author"],
         state=z["columns"],ticks=z["ticks"],twins=z["twins"],reader=z["reader"],model=z["net"],extra=z["projection"],
         trial=z["trials"],branches=z["earlier"],exam=digest(path/"exam.json"),repeat=digest(path/"replay.json"),
         elapsed=primary["seconds"],again=repeat["seconds"],peak=primary["peak"],ready=primary["setup"]))
    totals.panels(t,key["seed"],key["arm"])


def study(t,i,tok):
    p=ROOT/f"v2whetstonecpu{i}"
    author=ROOT/f"v2foreshadowreturn{i}"/"author_forecast"
    lesson=ROOT/f"v2foreshadow{i}"
    book=ROOT/f"v2seafoldcourse{i}"
    for mode in ("tiny","full"):
        base=practice(t,p,i,mode,author,lesson)
        if base is None:continue
        fitted={"old":(base[0]["audit"]["initial"],None)}
        for arm in totals.ORDER[1:]:
            if (p/(mode+"_"+arm)/"fit.json").is_file():
                fitted[arm]=training(t,p,dict(seed=i,mode=mode,arm=arm),base)
        if mode!="full":continue
        ready=[a for a in totals.ORDER if (p/("full_cuda_"+a)/"replay.json").is_file()]
        if not ready:continue
        assert ready[0]=="old"
        views=g.views(i,read(lesson/"deck.json")["stories"])
        for a in ready:
            evaluate(t,p,author,lesson,book,tok,views,dict(seed=i,arm=a),base,fitted[a])
        totals.paired(t,i,ready)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):study(t,i,tok)
    for table,rows in t.items():
        for j in range(0,len(rows),600):
            report.output("whetstone_%s_%02d.csv"%(table,j//600+1),rows[j:j+600])
    print("WHETSTONE",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
