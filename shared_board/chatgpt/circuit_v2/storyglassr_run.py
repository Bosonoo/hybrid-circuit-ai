"""STORYGLASSR. Check the recorded contrasts before the revised live reading and independent replay."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyglass_run as first
import storyglassr_cases as task
from storyglassr_cases import contact,prior
from storyglass_run import parent,cell,digest,read,keep,signature,relay,N

LOCK="be22a0f215673885bcb7a3e4b7a5d091f1fef06ef74dbeb05a3430af510c20cf"
CODE=sorted(set((*first.CODE,"storyglassr_run","storyglassr_cell","storyglassr_cases")))
ORDERS=tuple((block,*o) for block in task.SETS for o in first.ORDERS[16:])


def folder(h,a,i,k):
    return h/("v2storyglassr"+k+a+str(i))


def config(h,a,i,k,get=read):
    p=first.home(h,a,i,k)
    raw=get(p/"settings.json")
    assert raw==dict(first.config(h,a,i,k,get),torch=raw["torch"])
    assert get(p/"restart.json")==first.proof(p) and task.lock()==LOCK
    return dict(actor=a,seed=i,course=k,lock=LOCK,prior=digest(p/"restart.json"),
           settings=digest(p/"settings.json"),order=signature(ORDERS),torch=str(torch.__version__),
           ridge=contact.RIDGE,fee=contact.FEE,random=contact.SALT+i,old=digest(p/"fit.json"),
           code={n:digest(Path(__file__).with_name(n+".py")) for n in CODE})


def saved(h,a,i,k,get=read):
    p=first.home(h,a,i,k)
    reference={}
    rows=[]
    w=None
    fit=""
    for pos,o in enumerate(first.ORDERS):
        if pos==16:
            w=first.fit(rows,i)
            assert get(p/"fit.json")==dict(fit=w,source=signature(rows),seal=digest(p/"settings.json"))
            fit=digest(p/"fit.json")
        prev=digest(parent.item(parent.folder(h,a,i,k),*o[:2]))
        info=first.describe(o,digest(p/"settings.json"),prev,fit)
        evidence=first.verify_part(first.shot(p,o),info,get)
        reference[o]=evidence
        rows.extend(evidence["examples"])
    assert get(p/"result.json")==first.finish(p,rows,w)
    return rows,w,reference


def choices(rows,w,t,block):
    qs=[task.phrase(block if r["held"] else "repeat",r["panel"],r["kind"]) for r in rows]
    return contact.accept(qs,t,first.votes(rows,w))


def screen(rows,i,w,seal):
    controls=task.learn(rows[:192],i)
    ds=choices(rows,w,controls,"repeat")
    return dict(setup=seal,fit=controls,practice=signature(rows[:192]),decisions=signature(ds),
                **task.result(rows,ds))


def shot(path,o):
    return path/(o[0]+"_"+o[1]+str(o[2])+"_"+o[3]+".json")


def examine(active,archive,panel,d,k,block,weights,utility,reference):
    (author,light,tiles),reader,head,old=active
    z,docs,_=archive
    start=parent.src.key(z)
    rails=relay.rc.alphabet()
    passages=parent.traces(author,rails,docs)
    display=parent.Display(light,tiles,d,[row[2] for row in passages])
    question=task.phrase(block,panel,k)
    x,stage=author.proposed(z[1],[question]*N)
    before=parent.fingerprint(stage[1])
    feature=cell.forecast(author,stage,x,rails,passages[d][0],passages[1-d][0],old)
    selected=contact.accept([question]*N,utility,first.votes(feature,weights))
    opening=torch.tensor([r["choose"]>0. for r in selected])
    limit=64 if k in prior.KINDS[:2] else 12
    granted=torch.ones(N,dtype=torch.bool)
    answers={}
    seals=[]
    def say(label,state):
        reply,after=parent.base.decode_batch(author,state,author.port.mask,None,limit,True)
        answers[label]=reply
        seals.append((label,parent.fingerprint(after)))
        assert before==parent.fingerprint(stage[1])
    def see(mode,view,mask):
        calls=[]
        def peek(j):
            calls.append(j)
            return display.read(view,j)
        ready,share=cell.observe(author,stage,mask,peek,reader,head,mode)
        assert calls==torch.nonzero(mask).flatten().tolist()
        assert not share[~mask].any()
        return ready,share
    attempted,_=see("joint","own",opening)
    say("choice",attempted)
    reply=[signature(x) for x in answers["choice"]]
    if block=="repeat":
        # Access to prior comparisons is examiner-only, after the generated reply.
        examples=reference["examples"]
        assert start==reference["initial"] and before==reference["pre"]
        assert all(all(row[n]==v for n,v in f.items()) for f,row in zip(feature,examples,strict=True))
        assert all(a==r["answers"]["paper" if b else "none"]["reply"]
                   for a,r,b in zip(reply,examples,opening,strict=True))
        for j,t in enumerate(opening):
            if t:
                assert display.info["own",j]["exact"]==examples[j]["legible"]
    else:
        say("none",author.admit(stage,~granted,None))
        for mode,view,key in (("joint","own","paper"),("joint","other","rival"),
                              ("joint","blank","blank"),("first","own","first")):
            startpoint,shares=see(mode,view,granted)
            say(key,startpoint)
            if key=="paper":
                for j,r in enumerate(feature):
                    r.update(first=float(shares[j,0]),winning=int(shares[j].argmax()))
        say("old",author.admit(stage,granted,lambda j:display.read("own",j)))
        assert all(answers["choice"][j]==answers["paper" if v else "none"][j]
                   for j,v in enumerate(opening))
        visible={view:[display.info[view,j] for j in range(N)] for view in ("own","other","blank")}
        examples=prior.assess(docs,panel,d,k,feature,answers,visible)
    assert start==parent.src.key(z)
    return dict(initial=start,pre=before,after=signature(seals),votes=signature(selected),
                selected=opening.int().tolist(),reply=reply,trial=signature(examples),examples=examples)


def spec(o,setup,fit,prev):
    return dict(order=list(o),config=setup,training=fit,earlier=prev)


def confirm(record,spec,w,utility):
    assert record["setup"]==spec and record["elapsed"]>0.
    r=record["result"]
    e=r["examples"]
    block,panel,d,k=spec["order"]
    assert r["trial"]==signature(e) and len(e)==N
    votes=choices(e,w,utility,block)
    assert r["votes"]==signature(votes)
    assert r["selected"]==[int(x["choose"]>0) for x in votes]
    for j,item in enumerate(e):
        assert (item["panel"],item["draw"],item["kind"],item["j"],item["held"])==(panel,d,k,j,1)
        assert item["answers"]["none"]==item["answers"]["blank"]
        v="paper" if r["selected"][j] else "none"
        assert r["reply"][j]==item["answers"][v]["reply"]
    return e


def report_all(root,data,fit,w):
    doc={}
    for block,rows in data.items():
        ds=choices(rows,w,fit["fit"],block)
        s=task.result(rows,ds)
        if block=="repeat":
            assert all(s[k]==fit[k] for k in s) and signature(ds)==fit["decisions"]
        doc[block]=dict(decisions=signature(ds),table=signature(rows),**s)
    return dict(exam=digest(root/"screen.json"),receipts=[digest(shot(root,o)) for o in ORDERS],
                passed=int(all(v["timing"]["passed"] for v in doc.values())),scores=doc)


def proof(root):
    return dict(result=digest(root/"result.json"),groups=len(ORDERS),selected=N*len(ORDERS))


@torch.inference_mode()
def run(h,a,i,k,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("screen","trial","all","restart")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=folder(h,a,i,k)
    root.mkdir(exist_ok=True)
    setup=keep(root/"settings.json",config(h,a,i,k))
    rows,w,ref=saved(h,a,i,k)
    fit=screen(rows,i,w,setup)
    s=keep(root/"screen.json",fit)
    if phase=="screen":
        print(a,i,k,fit["timing"])
        return
    world=first.session(h,a,i,k)
    data={key:list(rows[:192]) for key in task.SETS}
    again=phase=="restart"
    current=None
    for pos,o in enumerate(ORDERS):
        block,panel,d,q=o
        reference=ref[panel,d,q]
        info=spec(o,setup,s,reference["trial"])
        out=shot(root,o)
        if again or not out.exists():
            if current!=(panel,d):
                archive=first.roots(h,a,i,k,panel,d)
                current=(panel,d)
            if again:
                assert out.is_file()
            start=time.perf_counter()
            result=examine(world,archive,panel,d,q,block,w,fit["fit"],reference)
            if again:
                assert read(out)["result"]==result
            else:
                keep(out,dict(setup=info,result=result,elapsed=time.perf_counter()-start))
        data[block].extend(confirm(read(out),info,w,fit["fit"]))
        if pos%4==3:
            print(a,i,k,phase,block,pos+1,flush=True)
            if phase=="trial":
                return
    final=report_all(root,data,fit,w)
    if again:
        assert read(root/"result.json")==final
    keep(root/"result.json",final)
    if again:
        keep(root/"restart.json",proof(root))
    print(a,i,k,phase,[v["timing"] for v in final["scores"].values()])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5])
