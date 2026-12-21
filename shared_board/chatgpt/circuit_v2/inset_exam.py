"""INSET. Real optical display transfer and questions from an identical pre-answer state."""
import argparse
from pathlib import Path
import sys
import time
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from inset_fit import (read,folder,config,prepared,restore,Pins,Writing,digest,ARMS,BODIES,store,signature)
from inset_cases import CONTINUE,QUESTIONS,ASK
from inset_measure import screen,conclusions,coverage,next_lines,EVENTS,VIEWS,MODES,LENGTH
from foldback_run import (observation,load,atlas,pages,recover,noises,private,fingerprint,CAP)
from backwash_run import config as validate


def settings(root,arm,i):
    tag="fade"+arm+str(i)
    q=root/("v2foldback"+tag)
    original=read(q/"result.json")
    prev=read(q/"settings.json")
    prior=validate(q,prev,original)
    fit=folder(root,arm,i)
    fitinfo=read(fit/"result.json")
    assert fitinfo["locked"]==signature(read(fit/"settings.json"))
    return dict(fit=digest(fit/"result.json"),parent=prior["signature"],question=prior["reference"],
          arm=arm,seed=i,cap=CAP,story=LENGTH,phase="fade",method="greedy",charge="all or hold",versions=list(ARMS),
          code={k:digest(Path(__file__).with_name(k+".py")) for k in
             ("inset_exam","inset_measure","foldback_run","foldback_cases","inset_fit","inset_body","inset_cell")})


def process(tag,fn,out,filename):
    path=out/(filename+".json")
    if not path.exists():
        start=time.monotonic()
        y,tape=fn()
        answers=path.with_suffix(".private")
        private(answers,tape)
        store(path,dict(**y,setup=tag,words=digest(answers),seconds=time.monotonic()-start))
    z=read(path)
    assert z["setup"]==tag and z["words"]==digest(path.with_suffix(".private"))
    return read(path.with_suffix(".private")),digest(path)


def obtain(reader,d,obs,state,live,h,rng,ref):
    start=reader.start(state)
    s=reader.see(start,obs,live)
    assert fingerprint(s[:-1])==ref
    y={}
    before=fingerprint(s)
    y["prop"],m=reader.say(s,[QUESTIONS[2]]*12,rng,CAP)
    y["name"],n=reader.say(m,[QUESTIONS[3]]*12,rng,CAP)
    y["first"],u=reader.say(s,[ASK[0]]*12,rng,CAP)
    y["visible"],v=reader.say(s,[ASK[1]]*12,rng,CAP)
    assert fingerprint(s)==before
    return dict(source=h+"_"+d,seen=before,ordinary=ref,prop=fingerprint(m),name=fingerprint(n),
                first=fingerprint(u),printed=fingerprint(v)),y


def append(reader,obs,state,rng):
    s=reader.see(reader.start(state),obs,False)
    before=fingerprint(s)
    y,m=reader.say(s,[CONTINUE]*12,rng,LENGTH)
    assert fingerprint(s)==before and fingerprint(s[:-1])==fingerprint(state)
    return dict(begin=before,after=fingerprint(m)),y


@torch.inference_mode()
def run(root,arm,i):
    p=folder(root,arm,i)
    out=p/"exam"
    cfg=read(p/"settings.json")
    setup=settings(root,arm,i)
    out.mkdir(exist_ok=True)
    if not (out/"settings.json").exists():
        store(out/"settings.json",setup)
    ident=digest(out/"settings.json")
    assert read(out/"settings.json")==setup
    reader,port,origin=prepared(root,arm,i,"fade")
    assert config(arm,i,origin)==cfg
    pins=Pins(reader.net.embedding.weight,port)
    nets={v:restore(p,cfg,v) for v in ARMS}
    scratch={v:screen(net,pins,port) for v,net in nets.items()}
    summary=conclusions(scratch)
    check=dict(settings=ident,screen=scratch,results=summary)
    if not (out/"screen.json").exists():
        store(out/"screen.json",check)
    assert read(out/"screen.json")==check
    print(arm,i,summary,flush=True)
    q=root/("v2foldbackfade"+arm+str(i))
    old=read(q/"result.json")
    record=read(q/"settings.json")
    lens,light=load(root/"v2keywaylens","lines")
    bank,stamp=atlas(root)
    drafts,basis=recover(root,arm,i,"fade",origin,light["weights"],stamp)
    assert record==basis
    exposure={}
    for source in (*VIEWS,"blank"):
        views=[]
        for j,page in enumerate(pages(drafts,source)):
            measured=observation(lens["light"],bank,j,page)
            check=next(x for x in old["lights"] if x["j"]==j and x["source"]==source)
            assert check["valid"]==int(measured is not None)
            if measured is None:
                measured=np.empty(0,dtype=np.int16)
            assert len(port.encode(measured))==check["pieces"]
            views.append(measured)
        exposure[source]=views

    earlier=torch.load(q/"paused.pt",map_location="cpu",weights_only=True)
    rng=noises(i)
    decisions={}
    papers={}
    receipts={}
    for method in MODES:
        for k,field in nets.items():
            writer=Writing(reader,port,pins,field)
            for h in EVENTS:
                for source in VIEWS:
                    live=method=="live"
                    name="_".join((method,k,h,source))
                    ref=old["states"][h+"_"+(source if live else "direct")][0]
                    def ask():
                        return obtain(writer,source,exposure[source],earlier[h],live,h,rng,ref)
                    decisions[name],receipts[name]=process(ident,ask,out,name)
            print(arm,i,method,k,"four question batches",flush=True)
    table=coverage(drafts,decisions,old["rows"])
    interim=dict(questions=receipts,screen=digest(out/"screen.json"),setup=ident,**table)
    if not (out/"questions.json").exists():
        store(out/"questions.json",interim)
    assert read(out/"questions.json")==interim
    print(arm,i,table["verdict"],flush=True)
    more={}
    for k,field in nets.items():
        writer=Writing(reader,port,pins,field)
        for source in (*VIEWS,"blank"):
            code=k+"_"+source
            def line():
                return append(writer,exposure[source],earlier["sham"],rng)
            papers[code],more[code]=process(ident,line,out,"next_"+code)
    assert papers["real_blank"]==papers["swapped_blank"]
    scoring=next_lines(papers,old["rows"])
    final=dict(setup=ident,questions=digest(out/"questions.json"),continuation=more,**scoring)
    if not (out/"result.json").exists():
        store(out/"result.json",final)
    assert read(out/"result.json")==final
    print(arm,i,scoring["more"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("arm",choices=BODIES)
    parser.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(parser.parse_args()))
