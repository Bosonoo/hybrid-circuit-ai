"""AMEND. One continuous writer and independent, simulated counterfactual questions."""
import argparse
from pathlib import Path
import sys
import time
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import autograph_play as writer
from autograph_cases import (N,LIMIT,PARENTS,CONDITIONS,LENGTH,rows)
from autograph_course import NAMES
from autograph_play import fingerprint,ask,private,digest,read,store,torch
import amend_cases as tasks

LOCK="42169c0567ba3c1e9526eb6bb02da9ee400c5ce88e274da13580e49ab19d5a2e"


def folder(h,a,i,k):
    return h/("v2amend"+k+a+str(i))


def config(h,a,i,k):
    p=writer.folder(h,a,i,k)
    cfg=read(p/"settings.json")
    path=h/"v2books/edition1/alphabet.json"
    assert cfg["alphabet"]==digest(path)
    codec=Tokenizer.from_file(str(path))
    assert tasks.course(codec,NAMES)==LOCK
    settings=dict(arm=a,seed=i,version=k,model=cfg["loaded"],alphabet=cfg["alphabet"],course=LOCK,
                  source=digest(p/"word.json"),parent=digest(p/"settings.json"),
                  code={u:digest(Path(__file__).with_name(u+".py")) for u in
                        ("amend","amend_cases","autograph_play","autograph_cases","autograph_course")})
    return settings,codec


def branch(reader,mask,noise,start,key,d,task):
    names=[tasks.proposal(key,d,j) for j in range(N)]
    cue=[tasks.request(task,n) for n in names]
    trace={}
    def speak(tag,lines,s):
        before=fingerprint(s)
        answer,t=ask(reader,mask,[lines]*N if isinstance(lines,str) else lines,noise,LIMIT,s)
        assert before==fingerprint(s)
        trace[tag]=fingerprint(t)
        return answer,t
    tape={}
    if task=="copy":
        tape["now"],_=speak("now",cue,start)
    else:
        tape["ack"],s=speak("ack",cue,start)
        tape["now"],_=speak("now",tasks.AFTER,s)
        tape["break"],other=speak("break",tasks.BREAK,s)
        tape["later"],_=speak("later",tasks.AFTER,other)
        if task=="real":
            tape["item"],_=speak("item",tasks.ITEM,s)
    return tape,trace


def play(h,a,i,k,r,mask,restart):
    p=writer.folder(h,a,i,k)
    parent,proof=writer.paper(p,"word",read(p/"settings.json"))
    tape={}
    trace={}
    for d in (0,1):
        u=str(d)
        noise=writer.reads(i,"word",d)
        first=[x["request"] for x in rows("word")]
        answers,s=ask(r,mask,first,noise,LENGTH["name"],greedy=False)
        state=fingerprint(s)
        assert answers==parent[u]["opening"] and state==proof["trace"][u]["opening"]
        tape[u]={"opening":answers}
        trace[u]={"opening":state}
        for key in tasks.SETS:
            replies=tape[u][key]={}
            logged=trace[u][key]={}
            for task in tasks.BRANCHES:
                if restart and (key,d,task) not in tasks.CHECK:
                    continue
                replies[task],logged[task]=branch(r,mask,noise,s,key,d,task)
            assert fingerprint(s)==state
    return tape,trace


def report(cfg,codec,raw,tape,trace):
    trials=tasks.grade(tape,codec,NAMES)
    return dict(settings=tasks.signature(cfg),proof=digest(raw),trace=trace,
                trials=trials,totals=tasks.aggregate(trials))


def verify(p,cfg,codec):
    raw=p/"output.private"
    saved=read(p/"result.json")
    tape=read(raw)
    assert saved==report(cfg,codec,raw,tape,saved["trace"])
    return tape,saved


def replay(file,tape,trace):
    assert read(file/"restart.json")==expected(file,tape,trace)


def expected(file,tape,trace):
    proof=[]
    n=0
    for key,d,branch in tasks.CHECK:
        q=tape[str(d)][key][branch]
        proof.append(tasks.signature([q,trace[str(d)][key][branch]]))
        n+=len(q)*N
    return dict(result=digest(file/"result.json"),checks=proof,replies=n)


@torch.inference_mode()
def run(h,a,i,k,stage):
    place=folder(h,a,i,k)
    cfg,codec=config(h,a,i,k)
    r,port,weights=writer.inherited(h,a,i,k)
    assert writer.settings(h,a,i,k,weights)==read(writer.folder(h,a,i,k)/"settings.json")
    place.mkdir(exist_ok=True)
    if stage=="exam" and not (place/"settings.json").exists():
        store(place/"settings.json",cfg)
    assert read(place/"settings.json")==cfg
    start=time.monotonic()
    if stage=="exam" and not (place/"result.json").exists():
        tape,trace=play(h,a,i,k,r,port.mask,False)
        raw=place/"output.private"
        private(raw,tape)
        store(place/"result.json",report(cfg,codec,raw,tape,trace))
    old,actual=verify(place,cfg,codec)
    if stage=="restart":
        tape,trace=play(h,a,i,k,r,port.mask,True)
        for key,d,task in tasks.CHECK:
            assert old[str(d)][key][task]==tape[str(d)][key][task]
            assert actual["trace"][str(d)][key][task]==trace[str(d)][key][task]
        if not (place/"restart.json").exists():
            store(place/"restart.json",expected(place,tape,trace))
        replay(place,old,actual["trace"])
    print(stage,a,i,k,round(time.monotonic()-start,2),
          [[r[k] for k in ("panel","copy","read","now","keep","later","imagined","both","passed")]
           for r in actual["totals"]],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=CONDITIONS)
    cli.add_argument("stage",choices=("exam","restart"))
    run(**vars(cli.parse_args()))
