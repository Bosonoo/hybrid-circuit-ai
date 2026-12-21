"""AUTHORSHIP. Measure an author's choice and exchange its trace after the choice.

Questions and later turns are identical within a batch. Fuse only consecutive
known inputs, never a predicted word. Halt each member on its own stop.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorship_cases as course
import authorship_play as old
import authorship_grade as judge
import giftbox_cases as g
from giftbox_run import opening,keep,fingerprint,digest,read,store,private
from book_reply import where
from authorship_cell import exchange,mute

N=g.N
FILES=("authorship_run","authorship_play","authorship_cases","authorship_cell","authorship_grade",
       "giftbox_cases","giftbox_run","giftbox_grade","book_reply","refrain_run","autograph_play")
LABELS=("free","given","syntax")
CHECKS=tuple(y for x in LABELS for y in (x,x+"_restart"))


def folder(h,a,i,k):
    return h/("v2authorshipchoice"+k+a+str(i))


def settings(a,i,k,info):
    return dict(actor=a,seed=i,condition=k,course=course.lock(),held=g.lock(),sha=info["sha256"],
          source=info["checkpoint"],size=info["count"],original=info["origin"],fit=info["fit"],
          mask=info["alphabet"],version=str(torch.__version__),sequences=g.signature([g.noise(i,j) for j in g.DRAWS]),
          limit=g.CAP,batch=N*len(judge.TRACES),block=8,variants=list(judge.TRACES),
          code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})


def truth_blind(reader,mask,body,text):
    # No world data or grading inputs. Same turn encoding as Reader.advance.
    x=torch.tensor([1,*reader.tokens(text),3,2],dtype=torch.long)
    n=len(body[0][0])
    for chunk in x.split(8):
        y,body=reader.net(chunk.expand(n,-1).contiguous(),body)
    logits=y[:,-1]
    active=torch.ones(n,dtype=torch.bool)
    outputs=[[] for _ in range(n)]
    blocked=[0]*n
    for _ in range(g.CAP):
        assert torch.isfinite(logits).all()
        chosen=logits.float().masked_fill(~mask,-torch.inf).argmax(-1)
        raw=logits.argmax(-1)
        assert mask[chosen].all()
        for j,token in enumerate(chosen.tolist()):
            if active[j]:
                blocked[j]+=int(not mask[raw[j]])
                if token!=3:
                    outputs[j].append(token)
        y,candidate=reader.net(chosen[:,None],body)
        body=where(active,candidate,body)
        logits=y[:,0]
        active=active&(chosen!=3)
        if not active.any():
            break
    return [dict(text=reader.decode(w),ids=w,reason="limit" if live else "end",blocked=b)
             for w,live,b in zip(outputs,active.tolist(),blocked,strict=True)],body


def join(s,t):
    assert fingerprint(s)==fingerprint(exchange(s,s))
    states=s,mute(s),exchange(s,t)
    for part in states[1:]:
        assert all(x is y for x,y in zip(s[:-1],part[:-1],strict=True))
        assert s[-1][1] is part[-1][1] and s[-1][2] is part[-1][2]
    return tuple(tuple(torch.cat(k,0) for k in zip(*parts,strict=True)) for parts in zip(*states,strict=True))


def requests(label,sw,r):
    if label!="syntax":
        return g.change(sw,r),g.QUERIES
    line=course.TRAVEL[0].format(c="red",d="blue",x=g.PLACES[r],y=g.PLACES[1-r])
    act=" ".join([course.BRIDGE[0],course.SWITCH[sw][0],line,"Say OK."])
    questions=tuple(tuple(q[j] for q in course.QUERIES) for j in (0,1))
    return act,questions


def play(w,seed,k,p,label,restart):
    choices={}
    states={}
    traces={}
    sha={}
    for d in g.DRAWS:
        key=str(d)
        reply,s=opening(w,seed,d,"free" if label=="free" else "given")
        q=p/(label+"_"+key+".pt")
        loaded=keep(q,s,restart)
        choices[key]=reply
        states[d]=loaded
        traces[key]=[fingerprint(((z[None],),)) for z in loaded[-1][0]]
        sha[q.name]=digest(q)
    if k=="owner":
        assert traces["0"]==traces["1"]
    visited={}
    turns={}
    worlds={}
    questions={}
    pause=course.PAUSES[0] if label=="syntax" else g.PAUSE
    for d in g.DRAWS:
        key=str(d)
        joined=join(states[d],states[1-d])
        visited[key]=fingerprint(joined)
        turns[key],ready=truth_blind(w.reader,w.port.mask,joined,pause)
        assert visited[key]==fingerprint(joined)
        visited[key+"p"]=fingerprint(ready)
        for sw,r in g.HISTORIES:
            route=f"{d}{sw}{r}"
            account,queries=requests(label,sw,r)
            worlds[route],body=truth_blind(w.reader,w.port.mask,ready,account)
            visited[route]=fingerprint(body)
            for t,series in enumerate(queries):
                for q,text in enumerate(series):
                    item=route+str(t)+str(q)
                    questions[item],after=truth_blind(w.reader,w.port.mask,body,text)
                    visited[item]=fingerprint(after)
            assert visited[route]==fingerprint(body)
        assert visited[key+"p"]==fingerprint(ready)
    if k=="owner":
        for z in (turns,worlds,questions):
            assert all(x[:N]==x[-N:] for x in z.values())
    return dict(opening=choices,traces=traces,pause=turns,worlds=worlds,questions=questions,
                state=visited,checkpoints=sha)


def examine(doc,label):
    return judge.summarize(doc,"free" if label=="free" else "given")


def verified(p,label,get=read):
    proof=get(p/(label+".json"))
    assert proof["settings"]==digest(p/"settings.json")
    path=p/(label+".private")
    assert proof["transcript"]==digest(path)
    doc=read(path)
    assert len(doc["checkpoints"])==2
    assert all(digest(p/f)==v for f,v in doc["checkpoints"].items())
    assert proof["checkpoints"]==doc["checkpoints"]
    rows,score=examine(doc,label)
    assert score==proof["result"] and proof["data"]==g.signature(rows)
    return doc,rows,proof


def receipt(p,label,doc):
    return dict(proof=digest(p/(label+".json")),mode=label,state=g.signature(doc["state"]),
           replay=g.signature(doc),answers=sum(map(len,doc["questions"].values())))


@torch.inference_mode()
def run(h,a,i,k,phase):
    start=time.monotonic()
    reader,port,info=old.inherited(h,a,i,k)
    cfg=settings(a,i,k,info)
    p=folder(h,a,i,k)
    p.mkdir(exist_ok=True)
    if not (p/"settings.json").is_file():
        store(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    w=SimpleNamespace(reader=reader,port=port)
    label=phase.split("_")[0]
    replay=phase.endswith("_restart")
    f=p/(label+".json")
    if replay:
        first,_,_=verified(p,label)
        doc=play(w,i,k,p,label,True)
        assert doc==first
        restored=receipt(p,label,doc)
        q=p/(phase+".json")
        if not q.is_file():
            store(q,restored)
        assert read(q)==restored
    elif not f.exists():
        doc=play(w,i,k,p,label,False)
        rows,score=examine(doc,label)
        path=p/(label+".private")
        private(path,doc)
        store(f,dict(settings=digest(p/"settings.json"),transcript=digest(path),
               checkpoints=doc["checkpoints"],data=g.signature(rows),result=score,
               seconds=time.monotonic()-start))
    _,_,result=verified(p,label)
    print(a,i,k,phase,result["result"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=g.PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=course.COURSES)
    cli.add_argument("phase",choices=CHECKS)
    run(**vars(cli.parse_args()))
