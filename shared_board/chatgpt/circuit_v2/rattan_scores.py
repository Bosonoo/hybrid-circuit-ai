"""RATTAN. Verify receipts, recompute scores and publish only selected counts and hashes."""
from collections import defaultdict
import math
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import report
from foreshadow_data import raw,mark
import foreshadow_grade as g
import rattan_grade as new
import whetstone_scores as earlier
import rattan_totals as totals

ROOT=report.DATA.resolve()
HERE=Path(__file__).resolve().parent
FORM=tuple((f,d,k)for f in g.DIRECT for d in range(4)for k in range(2))
PLANS=FORM+(("retained",0,0),("retained",0,1))+tuple(("later",q,k)for q in range(4)for k in range(3))


def read(p):return report.read(p.relative_to(ROOT))
def digest(p):return mark(p.read_bytes())
def seal(x):return mark(raw(x))


def sensor(t,root,i,m,prior):
    file=root/(m+".json")
    data=read(file)
    q=data["proof"]
    x,origin=prior
    assert q["collect"]==origin and (i,m)==(q["seed"],q["mode"])
    assert q["size"]==1562 and q["count"]==x["count"]and q["turns"]==x["turns"]
    assert q["columns"]==len(x["columns"])and q["author"]==x["config"]["author"]
    assert q["pack"]==digest(root/(m+".npz")) and q["table"]==digest(HERE/"rattan_pack.py")
    for arm,r in q["regions"].items():
        assert r["code"]=={k:digest(HERE/(k+".py"))for k in r["code"]}
        assert r["fields"]==14371 and r["maximum"]<.001
        p=ROOT/f"v2wickerr{i}"/("varied_"+r["relation"])
        val=read(p/"fit.json")["proof"]
        assert r["study"]==digest(p/"fit.json") and r["origin"]==val["trained"]
        assert r["coefficients"]==val["weight"] and r["replay"]==digest(p/"replay.json")
        ck=r["check"]
        if m=="tiny":assert ck["causal"]==ck["same"]==1 and ck["zero"]==x["audit"]["initial"] and ck["tokens"]==384
        t["sensors"].append(dict(seed=i,mode=m,arm=arm,size=q["size"],input=q["incoming"],alignment=q["positions"],
            replies=q["turns"],pieces=q["count"],collect=q["collect"],pack=q["pack"],receipt=digest(file),
            seconds=data["elapsed"],learnt=r["fields"],stage=r["study"],original=r["origin"],region=r["region"],
            code=seal(r["code"]),extra=q["table"],test=r["replay"],maximum=r["maximum"],
            parity=ck.get("same",-1),future=ck.get("causal",-1),tokens=ck.get("tokens",-1)))
    return q


def training(t,p,key,source,observation):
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
    assert s["parent"]==digest(HERE/"whetstone_train.py")and s["source"]==digest(HERE/"rattan_train.py")
    assert s["sensor"]==digest(p/(mode+".json"))and s["stamp"]==observation["pack"]
    assert s["region"]==observation["regions"]["pooled"if a=="pooled"else "linked"]["region"]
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
    t["fits"].append(dict(**key,region=s["region"],input=s["sensor"],params=s["params"],initial=s["init"],trained=end["trained"],author=s["author"],
             collection=s["collect"],rate=s["rate"],order=s["order"],size=s["batch"],permutation=s["permutation"],
             before=end["pre"],checkpoint=pre["checkpoint"],witness=seal(pre["witness"]),fit=digest(d/"fit.json"),
             program=s["source"],start=updates[0]["loss"],last=updates[-1]["loss"],ear1=u,proposal1=v,read1=o,
             ear2=x1,proposal2=y1,read2=o1,elapsed=first["elapsed"]+last["elapsed"],setup=first["setup"]+last["setup"]))
    return end["trained"],digest(d/"fit.json")


def evaluate(t,folder,author,lesson,book,tok,views,key,base,params):
    control=key["arm"]in ("old","live")
    path=folder/("full_cuda_"+key["arm"])
    dev="cuda"
    primary=read(path/"exam.json")
    repeat=read(path/"replay.json")
    z=primary["proof"]
    x,origin=base
    assert z==repeat["proof"] and z["seed"]==key["seed"]and z["arm"]==key["arm"]
    assert z["device"]==dev and z["learn"]=="cpu"and z["mode"]=="full"
    assert z["author"]==x["config"]["author"] and z["collect"]==origin and z["columns"]==(28581 if control else 30015)
    assert z["projection"]==params[0] and z["fit"]==params[1] and z["params"]==x["params"]
    code="whetstone_exam.py"if control else "rattan_exam.py"
    assert z["reader"]==digest(HERE/code) and len(z["items"])==len(PLANS)
    assert z["earlier"]==digest(lesson/"branches.json") and z["trials"]==digest(book/"queries.json")
    mask=read(book/"queries.json")["legal"]
    if not control:
        assert z["fields"]==14371 and z["constants"]==4096*209
        assert z["resume"]["archive"]==digest(path/"pending.npz")
        story=read(path/"common_0_0.json")["story"]
        assert z["resume"]["after"]==story["end"]and z["resume"]["record"]==mark(json.dumps(story,sort_keys=True,allow_nan=False).encode())
        t["resume"].append(dict(**key,fields=z["fields"],constants=z["constants"],region=z["region"],**z["resume"]))
    monitor=key["arm"]in totals.EFFECT or key["arm"]=="live"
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
                    if isinstance(v,dict)and "ids"in v and k not in ("copy","swap","zero","transfer","sham","owner")}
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
             before=v.get("lead",""),other=v.get("transfer_donor",""),owner=v.get("owner_donor",""),start=v.get("story",v.get("0"))["start"],
             end=v.get("story",v.get("0"))["end"]))
        if form=="retained":g.old(t,key,tok,mask,step,v)
        elif form=="later":g.later(t,key,tok,mask,step,v,views)
        else:
            use={a:b for a,b in v.items()if a not in new.MODES}if control else v
            new.direct(t,key,tok,mask,step,use,views)
    t["exam"].append(dict(**key,learn=z["learn"],device=z["device"],params=z["params"],author=z["author"],
         state=z["columns"],ticks=z["ticks"],twins=z["twins"],reader=z["reader"],model=z["net"],extra=z["projection"],
         trial=z["trials"],branches=z["earlier"],exam=digest(path/"exam.json"),repeat=digest(path/"replay.json"),
         elapsed=primary["seconds"],again=repeat["seconds"],peak=primary["peak"],ready=primary["setup"]))
    totals.panels(t,key["seed"],key["arm"])


def study(t,i,tok):
    p=ROOT/f"v2whetstonecpu{i}"
    root=ROOT/f"v2rattan{i}"
    author=ROOT/f"v2foreshadowreturn{i}"/"author_forecast"
    lesson=ROOT/f"v2foreshadow{i}"
    book=ROOT/f"v2seafoldcourse{i}"
    for mode in ("tiny","full"):
        if not (root/(mode+".json")).is_file():continue
        base=earlier.practice(t,p,i,mode,author,lesson)
        observed=sensor(t,root,i,mode,base)
        fitted={"old":(base[0]["audit"]["initial"],None)}
        for arm in totals.ORDER[2:]:
            if (root/(mode+"_"+arm)/"fit.json").is_file():
                fitted[arm]=training(t,root,dict(seed=i,mode=mode,arm=arm),base,observed)
        if mode!="full":continue
        def folder(a):return p if a in ("old","live")else root
        ready=[a for a in totals.ORDER if (folder(a)/("full_cuda_"+a)/"replay.json").is_file()]
        if not ready:continue
        assert ready[0]=="old"
        if "live"in ready:
            fitted["live"]=earlier.training(defaultdict(list),p,dict(seed=i,mode=mode,arm="live"),base)
        views=g.views(i,read(lesson/"deck.json")["stories"])
        for a in ready:
            evaluate(t,folder(a),author,lesson,book,tok,views,dict(seed=i,arm=a),base,fitted[a])
        totals.paired(t,i,ready)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):study(t,i,tok)
    for table,rows in t.items():
        for j in range(0,len(rows),600):
            report.output("rattan_%s_%02d.csv"%(table,j//600+1),rows[j:j+600])
    print("RATTAN",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
