"""CITATION. Replay both courses and ask unfamiliar questions on frozen histories."""
from pathlib import Path
import argparse
import time
import re
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from citation_fit import (MODELS,config,read,digest,signature,raw_weights,
       directory,baseline,cases,restore,BLIND,proof,open_body,VARIANTS)
from citation_cases import ACTIONS,ROLES,SIZE
from wholeword_run import (listen,parent_receipt,group_by_turns,save,encode_snapshot,collect,check_history,
       decode_snapshot,resume_path,QUESTIONS,BATCH,OTHER,CAP,AUDIT,route,VIEWS,SEAL,batches)
from wordtrace_run import hear,TIE


def settings(cfg,jobs,ref):
    return dict(training=signature(cfg),weights=jobs,baseline=ref,source={k:digest(
           Path(__file__).with_name(k+".py")) for k in ("citation_run","wholeword_run","wordtrace_run")},
           batch=BATCH,recall=CAP,other=OTHER,steps=AUDIT,variants=list(VARIANTS),
           views=list(VIEWS),deck=SEAL,extra=BLIND)


def create(root,arm,i):
    place=directory(root,arm,i)
    reader,port,weights=open_body(root,arm,i)
    n=sum(z.numel() for x in reader.net.initial(1) for z in x)
    cfg=read(place/"settings.json")
    assert cfg==config(arm,i,weights,n)
    ref=baseline(root,arm,i)
    prior=read(ref/"settings.json")
    assert signature(prior)==cfg["parent"]
    networks={}
    jobs={}
    for name,p,description in (("",place,cfg),("ref_",ref,prior)):
        for mode in VARIANTS:
            key=name+mode
            networks[key],completed=restore(p,mode,i,description)
            jobs[key]=completed["weights"]
    return place/"check",reader,port,networks,cfg,jobs


def prefix(body,port,nets,history):
    # Hooks are observers only. The same word competition drives each
    # ordinary case. Store only the first deposit for post-hoc accounting.
    if not history[0]:
        assert not any(history)
        return {},{}
    first,*others=list(zip(*history,strict=True))
    _,prior,trace=hear(body,port,nets,batches(first),{},False)
    for turn in others:
        _,ready=listen(body,port,nets,batches(turn),prior,False)
        prior={k:ready[k,"live"] for k in nets}
    return prior,{k:v.write for k,v in trace.items()}


def install(rows,deposits,answers,label):
    # Only simple queries in which the requested word appears in the first
    # line. The targets are read after generating the whole group.
    for j,(row,result) in enumerate(zip(rows,answers,strict=True)):
        seq=re.findall("[A-Za-z]+",row["turns"][0])
        gold=row[label]
        assert seq.count(gold)==1
        target=seq.index(gold)
        for k,w in deposits.items():
            score=float(w[j,target].max())
            result[k]["deposit"]=score


def run(root,arm,i):
    path,reader,port,allnets,cfg,jobs=create(root,arm,i)
    path.mkdir(exist_ok=True)
    file,ref=parent_receipt(root,arm,i,cfg["body"])
    params=settings(cfg,jobs,ref)
    save(path/"settings.json",params)
    if (path/"result.json").exists():
        receipt=read(path/"result.json")
        assert receipt["setup"]==signature(params)
        assert receipt["outputs"]==digest(path/"answers.private")
        return
    extra,tests,_,stamp,_=cases(root)
    assert stamp["code"]==params["extra"]
    results={}
    checkpoints={}
    start=time.monotonic()
    for key,items in list(tests.items())+list(extra.items()):
        blind=key in extra
        networks=allnets if blind else {k:allnets[k] for k in VARIANTS}
        limit=OTHER if key=="other" else CAP
        interventions=route(key) or key in ROLES
        views=(("live","swap","sham") if blind else VIEWS) if interventions else ("live",)
        check=key=="fresh_name_delay"
        histories=[x["turns"] for x in items]
        group=[None]*len(items)
        for ix in group_by_turns(histories):
            prior,weights=prefix(reader.net,port,networks,[histories[j][:-1] for j in ix])
            tail=[histories[j][-1] for j in ix]
            if interventions:
                assert all(ix[v^1]==(n^1) for v,n in enumerate(ix))
            if check:
                num=ix[0]//BATCH
                assert tail==[QUESTIONS[0][num]]*BATCH
                link=encode_snapshot(path/("before"+str(num)+".pt"),prior)
            rows,markers=collect(reader,port,networks,prior,views,tail,limit,check)
            if interventions:
                install([items[j] for j in ix],weights,rows,"expected" if blind else "target")
            if check:
                checkpoints[str(num)]=dict(prior=link,continuation=markers)
                assert all(len(x["steps"])==AUDIT for x in markers.values())
            for j,row in zip(ix,rows,strict=True):
                group[j]=row
        assert all(group)
        results[key]=group
        print(arm,i,key,len(group),round(time.monotonic()-start,2),flush=True)
    assert len(results)==len(tests)+len(extra)
    assert digest(file)==ref
    earlier=read(file)
    n=sum(check_history(k,g,earlier) for k,g in results.items())
    assert n==288 and len(checkpoints)==2
    assert all(raw_weights(x)==jobs[m] for m,x in allnets.items())
    assert raw_weights(reader.net)==cfg["body"]["sha256"]
    out=path/"answers.private"
    save(out,results)
    save(path/"result.json",dict(setup=signature(params),outputs=digest(out),
             histories=sum(map(len,results.values())),exact_parent=n,seconds=time.monotonic()-start,
             proofs=checkpoints))


def verify(root,arm,i):
    # Start in a separate process. No earlier question response, raw story
    # or answer list enters the continuation. Only its numeric snapshot and
    # the two subsequent public question strings are supplied.
    t=time.monotonic()
    path,reader,port,nets,cfg,jobs=create(root,arm,i)
    nets={k:nets[k] for k in VARIANTS}
    receipt=read(path/"result.json")
    settings0=read(path/"settings.json")
    assert settings0==settings(cfg,jobs,settings0["baseline"])
    assert receipt["setup"]==signature(settings0)
    resumed={}
    for j,question in enumerate(QUESTIONS[0]):
        claimed=receipt["proofs"][str(j)]
        saved=decode_snapshot(path/("before"+str(j)+".pt"),claimed["prior"])
        seen=resume_path(reader,port,nets,saved,[question]*BATCH)
        assert seen==claimed["continuation"]
        resumed[str(j)]=signature(seen)
    out=dict(result=digest(path/"result.json"),replayed=resumed,histories=len(resumed)*BATCH,
             steps=AUDIT,drift=0,variants=len(nets))
    save(path/"restart.json",out)
    print("verified",arm,i,out["histories"],AUDIT,round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("arm",choices=MODELS)
    parser.add_argument("seed",type=int,choices=(1,2,3))
    parser.add_argument("phase",choices=("generate","verify"))
    args=parser.parse_args()
    with torch.inference_mode():
        (run if args.phase=="generate" else verify)(args.root,args.arm,args.seed)
