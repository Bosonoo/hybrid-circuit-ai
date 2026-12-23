"""CLEARTURN. Test whether a later spelling current displaced a correct answer.

The original visit and its complete action trace are reproduced first. Only
the separately cloned worlds can change. No write to the stored policy.
"""
from contextlib import nullcontext,contextmanager
from hashlib import sha256
from unittest.mock import patch
from pathlib import Path
from copy import deepcopy
from shutil import disk_usage
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import clearturn_cases as study
import lifecase_run as base
import lifecase_control as alt
import clauseway_clock as cw
from clauseway_clock import sw,c,pc,stamp,digest,read,store,line,textof
from inset_cell import Inset

LOCK="98e0ac6ccd5ff5c3609a16e7bff7aec17ad959d8834464501c1f8493fd66f8cf"
FILES=("clearturn_shift","inset_body","marginaliar_release","clearturn_cases","clearturn_run","clauseway_clock","samewindow_run","samewindow_cases",
       "patchcord_cell","inset_cell","duplex_cell","paperkey_cell","liveink_cell","inkwell_cell",
       "samewindow_cell","samewindow_world","lifecase_run","lifecase_cell","lifecase_control","lifecase_gru")


def folder(h,a,i):
    return h/("v2clearturnshift"+a+str(i))


def config(h,a,i,get=read):
    parent=base.folder(h,a,i)
    ref=sw.folder(h,a,i)
    cfg=get(parent/"settings.json")
    assert (cfg["actor"],cfg["seed"])==(a,i)
    assert cfg["files"]==(alt.stages()if a=="bareequalres"else base.stages())
    assert get(ref/"restart.json")["main"]==digest(ref/"result.json")
    assert study.lock()==LOCK
    return dict(actor=a,seed=i,lock=LOCK,pack=cfg["checkpoint"],font=cfg["font"],
               proved=digest(parent/"samewindow"/"compared16.json"),settings=digest(parent/"settings.json"),
               visits=digest(ref/"result.json"),torch=cfg["torch"],
               files={k:digest(Path(__file__).with_name(k+".py"))for k in FILES})


def recorded(h,a,i,j,actor,atlas):
    """Only look at reference decisions after generating all actual decisions."""
    inputs={}
    observe=sw.audit_action
    def capture(actor,s,w,d,action,t):
        key=j,d["site"]
        if not d["row"]["turns"]and key in study.SITES:
            assert key not in inputs
            inputs[key]=deepcopy((s,w))
        return observe(actor,s,w,d,action,t)
    with patch.object(sw,"audit_action",capture):
        data=sw.totals(*sw.play(actor,*sw.initial(atlas,actor,i,j),save=lambda *_:None))
    p=sw.folder(h,a,i)
    f=sw.file(p,j)
    assert digest(f)==read(p/"result.json")["visits"][j]
    assert read(f)["score"]==data
    return inputs,data


def action(actor,s,w):
    x=actor.hand.desk
    seen=line(x.w,w.frame(),68)
    assert seen is not None
    text=textof(seen)
    cmd,t=actor.tick(w.frame(),s)
    decision=pc.verdict(t.body)
    look=int(t.body.choice==3)
    wait=1
    route=[]
    route.append([list(map(float,cmd.accepted)),int(cmd.withdraw)])
    while t.body.choice==3 and t.phase==1 and wait<c.MENU:
        w.apply(cmd.accepted,cmd.withdraw)
        assert w.time==t.ticks
        cmd,t=actor.tick(w.frame(),t)
        wait+=1
        route.append([list(map(float,cmd.accepted)),int(cmd.withdraw)])
    viewed=int(look and bool(t.body.viewed))
    active=int(t.body.choice in (0,1))
    path=dict(plan=decision,requested=look,viewed=viewed,ticks=wait,path=stamp(route),
              active=active,raw=int(cmd.drive[2]>=.65),choice=t.body.choice)
    if look and active:assert viewed
    return text,path,cw.integrated(x,t.body)


@contextmanager
def intercept(arm,trace):
    base_mix=Inset.combine
    original=cw.integrated

    def evidence(z,adjusted,later):
        assert bool(torch.isfinite(z).all()) and adjusted.shape==z.shape
        active=int(not torch.equal(adjusted,z))
        changed=int(not torch.equal(z.argmax(-1),adjusted.argmax(-1)))
        trace.append((int(later),active,changed))
        mute=arm=="both" or arm=="first"and not later or arm=="later"and later
        return z if mute else adjusted

    def mix(contact,z,table,k):
        assert k==0
        return evidence(z,base_mix(contact,z,table,k),False)

    def during(desk,body):
        field=desk.net.writer.field
        after=field.combine
        assert after.__func__ is base_mix
        def shift(z,table,k):
            assert k==0
            return evidence(z,after(z,table,k),True)
        with patch.object(field,"combine",shift):
            return original(desk,body)

    with patch.object(Inset,"combine",mix),patch.object(cw,"integrated",during):
        yield


def enabled(actor):
    desk=actor.hand.desk
    field=desk.net.writer.field
    assert field.combine.__func__ is Inset.combine
    before=field.combine
    a=torch.tensor([[4.,-4.]])
    table=torch.tensor([[[-4.,4.]]]),torch.ones(1,1)
    for arm in ("sham","first","later","both"):
        trace=[]
        def control(desk,body):
            return desk.net.writer.field.combine(a,table,0)
        with patch.object(cw,"integrated",control),intercept(arm,trace):
            x=desk.word.combine(a,table,0)
            y=cw.integrated(desk,None)
        assert (x.argmax().item(),y.argmax().item())==(int(arm not in ("both","first")),int(arm not in ("later","both")))
        assert trace==[(0,1,1),(1,1,1)]
        assert field.combine==before


def summary(answer,direct,goal,prior):
    if answer is None:return dict(emitted=0,finished=0,span=0,correct=0,shared=-1,same=0,
        first=0,early=0,first_stop=-1.,first_conf=-1.,ids="",echo="",stale=0)
    text,ids,dens=answer
    done=int(ids[-1]==3)
    ok=int(bool(goal)and c.matches(text,goal,prior)and done)
    return dict(emitted=1,finished=done,span=len(ids),correct=ok,shared=cw.common(direct,answer),
        same=int(ids==direct[1]),first=int(ids[0]==direct[1][0]),early=int(ids[0]==3),
        first_stop=dens[0][1],first_conf=dens[0][0],ids=stamp(ids),echo=sha256(text.encode()).hexdigest(),
        stale=int(bool(c.beginning(prior)) and text.strip()==c.beginning(prior) and goal!="name"))


def examine(actor,j,site,k,original,old):
    s,w=deepcopy(original)
    name,q,goal=study.panel(j,site)[k]
    before=sw.snap.identity(*original)
    if not k:assert w.message==q
    w.message=q
    w.changed=True
    x=actor.hand.desk
    seen=line(x.w,w.frame(),68)
    assert seen is not None and textof(seen)==q
    page=s.body.page
    body=deepcopy(page.language[:-2])if page.language else None
    key=dict(j=j,site=site,k=k,form=name,kind=("name"if goal=="name"else "ok"if goal=="OK"else "sum"if goal else "quiet"),
             eligible=int(goal!="name"or bool(c.beginning(w.note))),origin=before,screen=pc.picture(w.frame()))
    entries=[]
    cap=study.CAP if k else cw.study.LIMIT
    with patch.object(cw.study,"LIMIT",cap):
        direct=cw.raw(x,q,body,page.rng,bool(page.language))
        proof=None
        for arm in study.ARMS[1:]:
            events=[]
            with intercept(arm,events)if arm!="live"else nullcontext():
                question,route,value=action(actor,*deepcopy((s,w)))
            assert question==q
            if proof is None:
                proof=route
                live=value
                if not k:
                    assert route["plan"]==old["plan"]
                    if old["sent"]:
                        assert value is not None and value[1][-1]==3
                        delivered=(w.note if old["destination"]==0 else "")+value[0]
                        assert sha256(delivered.encode()).hexdigest()==old["receipt"]
            else:
                assert route==proof
                if arm=="sham":assert live==value
            evidence=dict(count=len(events),mix=sum(m for _,m,_ in events),
                initial=sum(m for v,m,_ in events if v==0),changed=sum(t for _,_,t in events))
            entries.append(dict(arm=arm,**evidence,**summary(value,direct,goal,w.note)))
    assert before==sw.snap.identity(*original)
    return dict(**key,**proof,limit=cap,delivered=(int(old["sent"])if not k else -1),
                rows=[dict(arm="author",count=0,mix=0,initial=0,changed=0,**summary(direct,direct,goal,w.note)),*entries])


def file(p,j,site):
    return p/("case%02d_%d.json"%(j,site))


@torch.no_grad()
def main(h,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("check","pilot","run","replay")
    assert a in base.l.FAMILIES and i in (1,2,3)
    assert disk_usage(h).free>13*2**30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=config(h,a,i)
    assert cfg["torch"]==str(torch.__version__)
    p=folder(h,a,i)
    src=base.folder(h,a,i)
    path,font=base.cradle(src)
    assert digest(font)==cfg["font"]
    code=alt.gru if a=="bareequalres"else base.l
    actor=code.load(path,cfg["pack"])
    atlas=np.load(font,allow_pickle=False)
    assert isinstance(actor.hand.desk.word,Inset)
    assert type(actor.hand.desk.word).combine is Inset.combine
    enabled(actor)
    if phase=="check":
        sw.check(actor,atlas,i)
        print("verified",a,i,LOCK)
        return
    again=phase=="replay"
    if again:assert (p/"result.json").is_file()
    p.mkdir(exist_ok=True)
    mark=store(p/"settings.json",cfg)
    for j in ((0,)if phase=="pilot"else (12,0)if again else (0,12)):
        sites=[t for b,t in study.SITES if b==j]
        if not again and all(file(p,j,t).is_file()for t in sites):continue
        begin=time.monotonic()
        prior,data=recorded(h,a,i,j,actor,atlas)
        for t in (sites[::-1]if again else sites):
            dest=file(p,j,t)
            if not again and dest.is_file():continue
            records=[]
            if (j,t) in prior:
                keys=range(len(study.panel(j,t)))
                for k in (reversed(keys)if again else keys):
                    r=examine(actor,j,t,k,prior[j,t],data["actions"][t])
                    records.append(r)
            else:assert t>=len(data["actions"])
            records.sort(key=lambda q:q["k"])
            counts=[sum(u["rows"][f]["correct"]for u in records)for f in range(6)]
            store(dest,dict(mark=mark,j=j,site=t,source=stamp(data),cases=records))
            print(a,i,phase,j,t,len(records),counts,round(time.monotonic()-begin,2),flush=True)
    if phase!="pilot":
        paths=[file(p,j,t)for j,t in study.SITES]
        assert all(read(z)["mark"]==mark for z in paths)
        res=store(p/"result.json",dict(files=[digest(x)for x in paths],setup=mark))
        if again:store(p/"restart.json",dict(summary=res,sequence=[2,1,0]))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
