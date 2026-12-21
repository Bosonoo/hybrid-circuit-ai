"""CAPTIONER. Answer independent questions with and without a prior view of the writer's submitted line."""
from pathlib import Path
import sys
import argparse
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

import captioner_cases as c
import scriptorium_run as src
import foldback_run as eye
from scriptorium_run import (ask,read,store,private,digest,signature,fingerprint,key,N,m)

FILES=("captioner_cases","captioner_run","calling_scores","scriptorium_play","scriptorium_run",
    "scriptorium_cell","scriptorium_cases","midstream_cases","midstream_run","book_reply",
    "refrain_run","foldback_run","foldback_cases","bookplate_world","bookplate_cell",
    "bookplate_cases","keyway_world","inset_cell","autograph_course","autograph_play","postmark_mount")
REPLAY=("return",0)


def folder(h,a,i,k):
    return h/("v2captioner"+k+a+str(i))


def prior(h,a,i,k):
    return src.folder(h,a,i,k,"graph")


def source(h,a,i,k,take=read):
    p=prior(h,a,i,k)
    setup=take(p/"settings.json")
    assert (a,i,k,"graph")==tuple(setup[x] for x in ("actor","seed","course","engine"))
    assert setup["hold"]==src.lock()
    assert all(digest(Path(__file__).with_name(s+".py"))==v for s,v in setup["code"].items())
    assert take(p/"restart.json")==src.proof(p,k,take)
    return p,setup


def config(h,a,i,k,setup):
    p=prior(h,a,i,k)
    return dict(actor=a,seed=i,course=k,code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES},
        seal=c.seal(),source=digest(p/"settings.json"),restored=digest(p/"restart.json"),
        weights=setup["body"],checkpoint=setup["source"],alphabet=setup["alphabet"],
        paper=read(h/"v2keywaylens"/"fit.json")["weights"],atlas=read(h/"letters.json")["sha256"],
        step=m.STEP,limit=c.CAP,count=setup["count"],engine="cpu",replay=list(REPLAY),
        software=str(torch.__version__))


def fetch(p,panel,d):
    record=read(p/(panel+".json"))["replay"][d]
    path=m.saved(p,panel,d)
    assert digest(path)==record["snapshot"] and d==record["draw"]
    snap=torch.load(path,map_location="cpu",weights_only=True)
    assert key(snap)==record["witness"]["start"]
    assert int(snap[2].sum())==record["witness"]["active"]
    return snap


def writer(h,a,i,k,ref):
    if k=="prior":
        reader,port,info=src.old.original.inherited(h,a,i,"independent")
    else:
        reader,port,info=src.old.inherited(h,a,i,k)
    assert all(info[x]==ref[y] for x,y in (("sha256","weights"),("count","count"),
                ("alphabet","alphabet"),("checkpoint","checkpoint")))
    assert reader.device.type=="cpu" and not reader.net.training
    assert not any(q.requires_grad for q in reader.net.parameters())
    weights,proof=eye.load(h/"v2keywaylens","lines")
    bank,seq=eye.atlas(h)
    assert proof["weights"]==ref["paper"] and seq==ref["atlas"]
    return reader,port,weights["light"],bank


def records(docs):
    # Nothing from the continuation or reference answers crosses into the view.
    return [[b["opening"]["text"] for b in row] for row in docs]


def inspect(world,lines,state):
    reader,port,light,bank=world
    if lines is None:
        return state,[]
    signals,quality=eye.stimulus(light,bank,port,lines)
    assert all(z[0]==2 and z[-1]==3 for z in signals)
    for r,s,seq in zip(quality,lines,signals,strict=True):
        r.update(excerpt=signature(s),pieces_hash=signature(seq),shown=len(s))
    return reader.advance(signals,state)[1],quality


def perform(world,snap,openings,panel,d):
    reader,port=world[:2]
    _,state,live=snap
    digest0=key(snap)
    assert len(live)==N
    out={}
    noise=torch.zeros(c.CAP,N,dtype=torch.float64)
    for page in c.PAGES:
        lines=None if page=="direct" else c.opening(openings,d,page)
        y,seen=inspect(world,lines,state)
        assert key(snap)==digest0
        first=fingerprint(y)
        answers={}
        for style,prompts in c.questions(panel).items():
            branch={}
            for k,msg in zip(c.MARKS,prompts,strict=True):
                r,_=ask(reader,port.mask,[msg]*N,noise,c.CAP,y,True)
                assert fingerprint(y)==first
                branch[k]=r
            answers[style]=branch
        out[page]=dict(entered=first,seen=seen,forks=answers)
        assert key(snap)==digest0
    return dict(start=digest0,active=live.long().tolist(),views=out)


def review(panel,books,r,pairs):
    assert len(pairs)==2 and N==12
    texts=records(books)
    items=[]
    for d,q in enumerate(pairs):
        t=r["replay"][d]
        assert q["start"]==t["witness"]["start"]
        assert sum(q["active"])==t["witness"]["active"]
        for j,b in enumerate(books[d]):
            story=b["story"]
            assert q["active"][j]==int(len(story["ids"])>=m.STEP)
        assert set(q["views"])==set(c.PAGES)
        for page,v in q["views"].items():
            if page=="direct":
                assert v["seen"]==[]
            else:
                lines=c.opening(texts,d,page)
                assert len(v["seen"])==N
                for j,e in enumerate(v["seen"]):
                    assert e["j"]==j and e["excerpt"]==signature(lines[j]) and e["shown"]==len(lines[j])
            assert set(v["forks"])==set(c.STYLES)
            for obj in v["forks"].values():
                assert set(obj)==set(c.MARKS) and all(len(g)==N for g in obj.values())
        items.extend(c.grade(panel,books,d,q))
    return items,c.analysis(items)


def verify(p,root,panel,take=read):
    records,_,ref=src.verify(root,panel,take)
    row=take(p/(panel+".json"))
    assert row["setup"]==digest(p/"settings.json") and row["source"]==digest(root/(panel+".json"))
    path=p/(panel+".private")
    assert row["work"]==digest(path)
    raw=read(path)
    items,stats=review(panel,records,ref,raw)
    assert row["items"]==signature(items) and row["stats"]==stats
    return raw,items,stats


def finish(p,stats):
    return dict(settings=digest(p/"settings.json"),
            results={panel:digest(p/(panel+".json")) for panel in c.PANELS},decision=c.decision(stats))


def seal(p,again):
    return dict(result=digest(p/"result.json"),replay=list(REPLAY),match=signature(again))


@torch.inference_mode()
def run(h,a,i,k,restart=False):
    root,setup=source(h,a,i,k)
    cfg=config(h,a,i,k,setup)
    dst=folder(h,a,i,k)
    if not restart:
        dst.mkdir(exist_ok=True)
    path=dst/"settings.json"
    if not path.exists() and not restart:
        store(path,cfg)
    assert read(path)==cfg
    world=writer(h,a,i,k,cfg)
    stats={}
    for panel in c.PANELS:
        docs,_,ref=src.verify(root,panel)
        response=dst/(panel+".json")
        if not restart and not response.is_file():
            start=time.monotonic()
            raws=[]
            for d in (0,1):
                z=perform(world,fetch(root,panel,d),records(docs),panel,d)
                raws.append(z)
                print(a,i,k,panel,d,round(time.monotonic()-start,2),flush=True)
            rows,grades=review(panel,docs,ref,raws)
            out=dst/(panel+".private")
            private(out,raws)
            store(response,dict(setup=digest(path),source=digest(root/(panel+".json")),work=digest(out),
                     items=signature(rows),stats=grades,seconds=time.monotonic()-start))
        _,_,stats[panel]=verify(dst,root,panel)
    result=finish(dst,stats)
    if not restart and not (dst/"result.json").is_file():
        store(dst/"result.json",result)
    assert result==read(dst/"result.json")
    if restart:
        panel,d=REPLAY
        docs=src.verify(root,panel)[0]
        again=perform(world,fetch(root,panel,d),records(docs),panel,d)
        assert again==verify(dst,root,panel)[0][d]
        receipt=seal(dst,again)
        if not (dst/"restart.json").is_file():
            store(dst/"restart.json",receipt)
        assert receipt==read(dst/"restart.json")
    print(a,i,k,"replay" if restart else "initial",result["decision"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=c.PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=c.COURSES)
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
