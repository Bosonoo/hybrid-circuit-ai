"""JOBCUE. Reproduce six blind readouts and change one part of the request at a time."""
import sys
from pathlib import Path
import time
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import jobcue_cases as c
import captioner_run as anchor
from captioner_run import ask,read,store,digest,signature,private,key
from jobcue_cases import N,CAP,PANELS

SEAL="d536c42262c131974cef858e41d70f12416b03e87c699b8b9568918f849ab0da"
FILES=("jobcue_cases","jobcue_run","captioner_run",*anchor.FILES)
COURSE="prior"


def folder(h,a,i):
    return h/("v2jobcue"+a+str(i))


def setup(h,a,i,take=read):
    assert c.seal()==SEAL
    p,cfg=anchor.source(h,a,i,COURSE,take)
    q=anchor.folder(h,a,i,COURSE)
    link=take(q/"settings.json")
    assert link==anchor.config(h,a,i,COURSE,cfg)
    proof=take(q/"result.json")
    assert proof["settings"]==digest(q/"settings.json")
    data=take(q/"restart.json")
    assert data["result"]==digest(q/"result.json")
    return p,q,link,dict(seal=SEAL,actor=a,seed=i,parent=digest(q/"settings.json"),
              writer=digest(p/"settings.json"),restart=digest(q/"restart.json"),
              weights=link["weights"],alphabet=link["alphabet"],replay=list(anchor.REPLAY),
              files={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
              torch=str(torch.__version__))


def repeat(anchor_record,new):
    assert anchor_record["start"]==new["start"] and anchor_record["active"]==new["active"]
    old=anchor_record["views"]["direct"]["forks"]
    for style,num in (("original","003"),("practice","111")):
        for k,mark in enumerate(c.MARKS):
            q=num if k==2 else style+str(k)
            assert old[style][mark]==new["answers"][q]


def evaluate(reader,mask,snap,panel):
    _,state,live=snap
    start=key(snap)
    noise=torch.zeros(CAP,N,dtype=torch.float64)
    replies={}
    for code,msg in c.prompts(panel).items():
        responses,_=ask(reader,mask,[msg]*N,noise,CAP,state,True)
        assert len(responses)==N and key(snap)==start
        replies[code]=responses
    return dict(start=start,active=live.long().tolist(),answers=replies)


def examine(p,q,panel,raw,take=read):
    old,_,_=anchor.verify(q,p,panel,take)
    books,_,ref=anchor.src.verify(p,panel,take)
    responses=[]
    assert len(raw)==len(old)==2
    for d,z in enumerate(raw):
        assert z["start"]==ref["replay"][d]["witness"]["start"]
        repeat(old[d],z)
        responses.extend(c.grade(panel,books,d,z))
    return responses,c.collect(responses)


def verify(dst,p,q,panel,take=read):
    f=dst/(panel+".private")
    meta=take(dst/(panel+".json"))
    assert meta["config"]==digest(dst/"settings.json") and meta["source"]==digest(q/(panel+".json"))
    assert meta["draws"]==digest(f)
    raw=read(f)
    rows,stats=examine(p,q,panel,raw,take)
    assert signature(rows)==meta["items"] and stats==meta["stats"]
    return raw,rows,stats


def finish(dst,panels):
    return dict(settings=digest(dst/"settings.json"),decision=c.decision(panels),
               sources={p:digest(dst/(p+".json")) for p in PANELS})


def receipt(dst,data):
    return dict(replay=list(anchor.REPLAY),observed=signature(data),result=digest(dst/"result.json"))


@torch.inference_mode()
def run(h,a,i,restart=False):
    torch.set_num_threads(1)
    p,q,ref,cfg=setup(h,a,i)
    dst=folder(h,a,i)
    if not restart:
        dst.mkdir(exist_ok=True)
        if not (dst/"settings.json").exists():
            store(dst/"settings.json",cfg)
    assert read(dst/"settings.json")==cfg
    reader,port,*_=anchor.writer(h,a,i,COURSE,ref)
    panels={}
    for panel in PANELS:
        target=dst/(panel+".json")
        if not target.exists() and not restart:
            st=time.monotonic()
            raw=[evaluate(reader,port.mask,anchor.fetch(p,panel,d),panel) for d in (0,1)]
            items,stats=examine(p,q,panel,raw)
            f=dst/(panel+".private")
            private(f,raw)
            store(target,dict(config=digest(dst/"settings.json"),source=digest(q/(panel+".json")),
                      draws=digest(f),items=signature(items),stats=stats,seconds=time.monotonic()-st))
            print(a,i,panel,round(time.monotonic()-st,2),flush=True)
        _,_,panels[panel]=verify(dst,p,q,panel)
    r=finish(dst,panels)
    if not restart and not (dst/"result.json").exists():
        store(dst/"result.json",r)
    assert read(dst/"result.json")==r
    if restart:
        pane,d=anchor.REPLAY
        fresh=evaluate(reader,port.mask,anchor.fetch(p,pane,d),pane)
        assert fresh==verify(dst,p,q,pane)[0][d]
        result=receipt(dst,fresh)
        if not (dst/"restart.json").exists():
            store(dst/"restart.json",result)
        assert result==read(dst/"restart.json")
    print(a,i,"repeated" if restart else "first",r["decision"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=c.site.PARENTS)
    parser.add_argument("i",type=int,choices=(1,2,3))
    parser.add_argument("--restart",action="store_true")
    run(**vars(parser.parse_args()))
