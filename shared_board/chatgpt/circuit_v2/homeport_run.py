"""HOMEPORT. Private measured histories only. No OS interfaces."""
from pathlib import Path
from time import monotonic
import sys,os
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import homeport_port as system
import homeport_turn as lab
from homeport_port import (site,actor,live,cases,sc,Desk,w,original,ready,page,room,desk)
from storymark_run import signed

PHASES=("exam","replay")
PROBES=("delayed","hold","cancel","closed")
MATCH=("sent","text","issued","reason","elapsed","actions","held","attempts","submitted",
       "visible","typed","fields","known","issue","blocked","missing")


def scripts():
    return {**system.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))
             for k in ("homeport_turn","homeport_run")}}


def snap(t,p,path,atlas,again):
    arr=lab.store(t,p)
    digest=original.stamp(arr)
    if not again and not path.exists():
        with path.open("xb")as stream:np.savez(stream,**arr)
    with np.load(path,allow_pickle=False)as x:loaded=dict(x)
    assert digest==original.stamp(loaded)
    z,r=lab.recover(loaded,atlas)
    assert np.array_equal(r.frame(),p.frame())
    assert t.person.core.elapsed==p.time==r.time and r.books==p.books
    return loaded,dict(state=digest,file=w.digest(path))


def case(net,pair,atlas,face,task,form,k,root,again):
    entry=live.initial(net,pair)
    t=actor.start(net,entry)
    p=Desk(atlas,*page(atlas,face,task,0))
    label=form+"_%02d"%k
    ask,hold,query=cases.requests(form,k,task)
    greet=task["posts"][1][0]
    data=dict(case=k,form=form,layout=w.stamp(task),requests=w.stamp([ask,hold,query]),
              visits=[],probes={},save={},ready=0)
    for j in range(3):
        if j:
            if not ready(t.person,p):break
            t,p=lab.between(net,t,p,atlas,*page(atlas,face,task,j))
        t,p,post=lab.runturn(net,t,p,atlas,reverse=again)
        data["visits"].append(post)
    data["length"]=p.time
    if len(data["visits"])<3 or not ready(t.person,p):return data
    cfg,question=page(atlas,face,task,3)
    assert query==question
    source,data["save"]["story"]=snap(t,p,root/(label+"_story.npz"),atlas,again)
    def trial(start,question,buttons=True,stop=False):
        history,ui=lab.recover(start,atlas)
        history,ui=lab.between(net,history,ui,atlas,cfg,question,buttons)
        return lab.runturn(net,history,ui,atlas,cancel=stop,reverse=again)
    if not again:data["probes"]["name"]=trial(source,query)[2]
    t,p,log=trial(source,greet)
    data["visits"].append(log)
    if ready(t.person,p):
        data["ready"]=1
        pause,data["save"]["pause"]=snap(t,p,root/(label+"_pause.npz"),atlas,again)
        for branch in reversed(PROBES)if again else PROBES:
            t,p,row=trial(pause,hold if branch=="hold"else ask,branch!="closed",branch=="cancel")
            data["probes"][branch]=row
            if branch=="delayed"and ready(t.person,p):
                art,data["save"]["art"]=snap(t,p,root/(label+"_art.npz"),atlas,again)
                data["probes"]["return"]=trial(art,query)[2]
    if again:data["probes"]["name"]=trial(source,query)[2]
    return data


def verify(data,h,i,a):
    checks={}
    if a!="off"or data["form"]!="earlier":return checks
    k=data["case"]
    old=sc.author.site(h,i,"rc")
    ref=sc.site(h,i)
    manifest=w.read(old/"write.json")["proof"]
    first=old/("story%02d.json"%k)
    fourth=ref/("pause%02d.json"%k)
    last=ref/"rc"/("click%02d.json"%k)
    assert manifest["records"][str(k)]==w.digest(first)
    assert w.read(ref/"prime.json")["proof"]["records"][str(k)]==w.digest(fourth)
    trail=w.read(ref/"rc"/"exam.json")["proof"]
    assert trail==w.read(ref/"rc"/"repeat.json")["proof"]and trail["records"][str(k)]==w.digest(last)
    items=w.read(first)["logs"]+w.read(fourth)["logs"]
    olddata=w.read(last)["results"]
    assert len(data["visits"])==len(items)
    for j,(x,y)in enumerate(zip(items,data["visits"],strict=True)):
        mismatch=[key for key in MATCH if x[key]!=y[key]]
        assert not mismatch,(k,j,mismatch)
        checks["start%d"%j]=x["actions"]
    for action in PROBES:
        assert (action in olddata)==(action in data["probes"])
        if action in olddata:
            x,y=olddata[action],data["probes"][action]
            mismatch=[key for key in MATCH if x[key]!=y[key]]
            assert not mismatch,(k,action,mismatch)
            checks[action]=x["actions"]
    return checks


def run(h,i,a,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    room(h)
    assert i in (1,2,3)and a in actor.ARMS and phase in (*PHASES,"check")
    t0=monotonic()
    root=site(h,i)/a
    if phase!="check":root.mkdir(exist_ok=True)
    net,pair,receipt=system.retrieve(h,i,a)
    face=receipt["earlier"]["face"]
    atlas,seal=desk.surface.atlas(h)
    q=site(h,i)/"port.json"
    assert seal==w.read(q)["tests"]["atlas"]
    proof=dict(seed=i,arm=a,policy=receipt["policy"],port=w.digest(q),atlas=seal,
               scripts=scripts(),interval=lab.world.GAP,cases={},ticks=0,
               limits=[lab.LIMIT,lab.BROWSE,lab.INK,lab.SETTLE],parity=0)
    again=phase=="replay"
    order=[(f,k,p)for f in cases.PANELS for k,p in enumerate(cases.cases(f))]
    for form,k,task in (reversed(order)if again else order):
        room(h)
        key=form+"_%02d"%k
        if phase=="check":
            # No scoring. Keep the same numerical travel and seal tests
            # in an isolated temporary private directory.
            import tempfile
            with tempfile.TemporaryDirectory(dir=site(h,i))as scratch:
                record=case(net,pair,atlas,face,task,form,k,Path(scratch),False)
                count=len(verify(record,h,i,a))
                assert a!="off"or count
                assert record==case(net,pair,atlas,face,task,form,k,Path(scratch),True)
                print("HOMEPORT rehearsal",i,a,count,round(monotonic()-t0,2),flush=True)
            return
        val=case(net,pair,atlas,face,task,form,k,root,again)
        val["controls"]=verify(val,h,i,a)
        proof["parity"]+=len(val["controls"])
        proof["cases"][key]=signed(root,key,val,again)
        n=sum(x["elapsed"]for x in val["visits"]+list(val["probes"].values()))
        proof["ticks"]+=n
        print("HOMEPORT",i,a,phase,key,len(val["visits"]),n,round(monotonic()-t0,2),flush=True)
    file=root/(phase+".json")
    if again:assert proof==w.read(root/"exam.json")["proof"]
    if file.exists():assert w.read(file)["proof"]==proof
    else:w.write(file,dict(proof=proof,seconds=monotonic()-t0))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
