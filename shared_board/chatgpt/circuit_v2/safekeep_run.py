"""SAFEKEEP. Replay intact practice and held histories. No new policy execution."""
from pathlib import Path
import argparse
import sys
import time
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import safekeep_cell as c
import inklingr_run as ir
import flyleaf_run as fly
import resonancer_scores as src
from resonancer_scores import (old,H,read,digest,signature,PARENTS,MODES,FRESH,rows,asks,second,
                                proof,grade,rc)
import report

FILES=("safekeep_cell","safekeep_run","inklingr_cell","inklingr_run","resonancer_scores",
       "resonancer_cell","resonance_scores","resonance_cell","flyleaf_cell","flyleaf_run",
       "flyleaf_measure","byheart_cell","marginalia_run","marginalia_measure","marginaliar_release",
       "provenance_checked","provenance_cases")
EDITIONS=("first","release",*second.TEST)
PAIRS={"hypothesis":"change","change":"hypothesis","commit":"suggest","suggest":"commit"}


def folder(h,a,i):
    return h/("v2safekeep"+a+str(i))


def spec(a,i):
    paths=[old.prior(H,a,i),old.folder(H,a,i),src.revision.folder(H,a,i),proof.folder(H,a,i)]
    return dict(arm=a,seed=i,rows=c.ROWS,width=rc.WIDTH,threshold=c.THRESHOLD,pieces=c.fly.LIMIT,
       length=rc.CAP,charge=c.fly.COST,arms=list(c.ARMS),panels=list(EDITIONS),
       sources=[digest(p/"restart.json") for p in paths],
       alphabet=digest(H/"v2books/edition1/alphabet.json"),
       software={x:digest(Path(__file__).with_name(x+".py")) for x in FILES})


def forecast(rails,msg,decode):
    ids=msg["ids"][:c.fly.LIMIT]
    text=msg["text"] if len(ids)==len(msg["ids"]) else decode(ids)
    z,n,cap=rc.probe(rails,text[:rc.CAP])
    return z,dict(prefix=signature(ids),chars=n,capped=cap,empty=int(not np.any(z)))


def train(a,i,rails,decode):
    practice=[]
    samples=[]
    p=old.folder(H,a,i)
    for v in MODES:
        block=fly.features(H,a,i,v,p,decode,rails,read)
        practice.extend(block)
        samples.extend(ir.crossed(block,old.read(old.prior(H,a,i)/(v+".private")),
                                            old.read(p/(v+".private"))))
    assert len(practice)==336 and len(samples)==192
    w=ir.c.train(samples,i)
    full=c.fly.calibrate(practice)["early"]
    return dict(slope=w["match"],full=full,practice=signature(practice),course=signature(samples),
          gain=sum(x["own"]*(1-x["direct"]) for x in samples),
          harm=sum(x["direct"]*(1-x["own"]) for x in samples))


def key(z):
    return z["panel"],z["draw"],z["j"],z["event"]


def group(q):
    ref={key(r):r for r in q}
    assert len(q)==len(ref)
    return ref


def early(rails,a,i,decode,raw,later):
    base=group(raw)
    other=group(later)
    assert len(raw)==len(later)==336 and set(base)==set(other)
    p=old.folder(H,a,i)
    first=[]
    fixed=[]
    for v in FRESH:
        text=old.read(p/(v+".private"))
        orders=rows(v)
        prompts=asks(v)
        for item in fly.features(H,a,i,v,p,decode,rails,read):
            x=key(item)
            _,d,j,e=x
            reply=text[str(d)][e]["direct"][j]
            assert item["direct_reply"]==base[x]["direct_reply"]==other[x]["direct_reply"]==signature(reply)
            assert item["own_reply"]==base[x]["own_reply"]
            z,fore=forecast(rails,reply,decode)
            assert fore["prefix"]==item["prefix"] and fore["chars"]==item["chars"]
            trace=c.compare(rails,src.owner(e,prompts,orders[j]),
                    src.owner(e,prompts,orders[(j+1)%12]),
                    src.owner(PAIRS.get(e,e),prompts,orders[j]),z)
            for k in ("direct","own","direct_stale","own_stale","direct_imagined","own_imagined"):
                assert item[k]==base[x][k]
            for dest,r in ((first,base[x]),(fixed,other[x])):
                assert all(item[k]==r[k] for k in c.fly.FIELDS)
                dest.append(dict(r,match=item["match"],fore=fore,trace=trace))
    return first,fixed


def extended(rails,a,i,decode,archive):
    p=proof.folder(H,a,i)
    out=defaultdict(list)
    texts={v:old.read(p/(v+".private")) for v in FRESH}
    orders={v:rows(v) for v in FRESH}
    frame={(v,f,t):second.messages(v,f,t) for v in FRESH for f in second.TEST for t in second.BRANCHES}
    for item in archive:
        v,d,j,e=key(item)
        f=item["frame"]
        text=texts[v]
        record=text["trials"][str(d)+"_"+f+"_"+e]
        msg=record["replies"]["direct"][j]
        assert signature(msg)==item["direct_reply"]
        bank=c.fly.charged(1)[0]
        generated=[text["opened"][str(d)][j],record["ack"][j]]
        if record["aside"] is not None:
            generated.append(record["aside"][j])
        for note in generated:
            bank=c.fly.update(rails,bank,note["text"])
        z,fore=forecast(rails,msg,decode)
        match=rc.signal(bank[:-1],z)
        def turns(t,k):
            messages,aside,q=frame[v,f,t]
            return [orders[v][k]["request"],messages[k]]+([aside] if aside else [])+[q]
        trace=c.compare(rails,turns(e,j),turns(e,(j+1)%12),turns(PAIRS[e],j),z)
        out[f].append(dict(item,fore=fore,trace=trace,match=match))
    assert all(len(out[f])==96 for f in second.TEST) and len(archive)==384
    return out


def evaluate(data,name,q,w):
    values=c.fly.matrix(q)["early"]
    original=c.fly.predict(values,np.asarray(w["full"]))
    choices=[c.branches(w["slope"],r["match"],val,r["trace"]) for r,val in zip(q,original,strict=True)]
    cross=name in second.TEST
    tasks=("*","suggest","commit") if cross else ("*","primary",*grade.EVENTS)
    for r,act,raw in zip(q,choices,original,strict=True):
        data["trials"].append(dict(edition=name,panel=r["panel"],draw=r["draw"],j=r["j"],event=r["event"],
            match=r["match"],legacy=float(raw),**r["fore"],**r["trace"],
            **{k:r[k] for k in ("direct","own","direct_stale","own_stale","direct_imagined","own_imagined",
                              "direct_reply","own_reply")},
            **{"ask_"+k:v for k,v in act.items()}))
    for arm in c.ARMS:
        responses=[c.choice(r,act[arm]) for r,act in zip(q,choices,strict=True)]
        for task in tasks:
            sel=[x for r,x in zip(q,responses,strict=True)
                      if task=="*" or r["event"]==task or task=="primary" and r["event"] in grade.PRIMARY]
            data["totals"].append(dict(edition=name,arm=arm,task=task,**c.total(sel),verified=signature(sel)))
        data["pairs"].append(dict(edition=name,arm=arm,**c.summary(q,responses)))


def assess(d):
    t={(x["arm"],x["task"]):x for x in d["totals"] if x["edition"]=="release"}
    a=t["hard","*"]
    assert a["n"]==336 and t["hard","primary"]["n"]==192
    top=max(t[k,"*"]["charged"] for k in ("never","unrelated","rotated"))
    gate=int(t["hard","change"]["stale"]<=2 and t["hard","object"]["lost"]<=2
          and t["hard","primary"]["correct"]>=t["match","primary"]["correct"]-2
          and a["charged"]>=top+20)
    pairs=[r for r in d["pairs"] if r["edition"] in second.TEST and r["arm"]=="hard"]
    assert len(pairs)==4
    transfer=int(all(r["threshold"] for r in pairs) and max(r["repairs"] for r in pairs)>=2)
    return dict(correct=a["correct"],direct=a["direct"],look=a["look"],lift10=a["charged"]-top,
      stale=t["hard","change"]["stale"],objects=t["hard","object"]["correct"],
      damaged=t["hard","object"]["lost"],ideas=t["hard","hypothesis"]["correct"],
      idea_delta=t["hard","hypothesis"]["correct"]-t["match","hypothesis"]["correct"],
      main=t["hard","primary"]["correct"],safeguard=gate,transfer=transfer,
      passed=gate*transfer,proof=signature(d))


def experiment(a,i,s):
    rails=rc.alphabet()
    decode=fly.decoder(H)
    w=train(a,i,rails,decode)
    _,raw,later,_,sig=src.prior(rails,a,i)
    left,right=early(rails,a,i,decode,raw,later)
    archive,proof_id=src.contrast(rails,a,i)
    groups=extended(rails,a,i,decode,archive)
    data=defaultdict(list)
    for name,q in [("first",left),("release",right),*((k,groups[k]) for k in second.TEST)]:
        evaluate(data,name,q,w)
    assert len(data["trials"])==1056
    return dict(config=signature(s),weights=w,traces=sig,other=proof_id,summary=assess(data),**data)


def verify(p,d):
    assert assess({k:d[k] for k in ("trials","totals","pairs")})==d["summary"]
    return dict(repeated=len(d["trials"]),table=d["summary"]["proof"],result=digest(p/"result.json"))


def once(a,i,restart):
    s=spec(a,i)
    p=folder(H,a,i)
    p.mkdir(exist_ok=True)
    if not (p/"settings.json").is_file():
        assert not restart
        old.store(p/"settings.json",s)
    assert old.read(p/"settings.json")==s
    t=time.perf_counter()
    d=experiment(a,i,s)
    if not (p/"result.json").is_file():
        assert not restart
        old.store(p/"result.json",d)
    assert old.read(p/"result.json")==d
    if restart:
        flag=verify(p,d)
        if not (p/"restart.json").is_file():
            old.store(p/"restart.json",flag)
        assert old.read(p/"restart.json")==flag
    print(a,i,"restart" if restart else "first",d["summary"],round(time.perf_counter()-t,2))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("actor",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    args=cli.parse_args()
    once(args.actor,args.seed,args.restart)
