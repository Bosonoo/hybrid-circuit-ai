"""INSETR. Real optical display transfer and questions from an identical pre-answer state."""
import argparse
from pathlib import Path
import sys
import time
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from inset_fit import (read,prepared,Pins,Writing,digest,ARMS,BODIES,store,signature)
from insetr_fit import folder,config,restore,seals
from inset_exam import append,process,obtain,settings as previous
from inset_cases import CONTINUE,QUESTIONS,ASK
from inset_measure import screen,conclusions,coverage,next_lines,EVENTS,VIEWS,MODES,LENGTH
from foldback_run import (observation,load,atlas,pages,recover,noises,private,fingerprint,CAP)
from backwash_run import config as validate


LINK={"real":"mixed","swapped":"exchanged"}


def settings(root,arm,i):
    meta=previous(root,arm,i)
    original=root/("v2inset"+arm+str(i))/"exam"
    parent=read(original/"result.json")
    assert parent["setup"]==digest(original/"settings.json") and read(original/"settings.json")==meta
    result=folder(root,arm,i)/"result.json"
    assert read(result)["version"]==signature(read(result.with_name("settings.json")))
    return dict(base=signature(meta),old=digest(original/"result.json"),update=digest(result),
            arm=arm,seed=i,versions=LINK,cap=CAP,length=LENGTH,
            source=digest(Path(__file__)))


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
    assert config(root,arm,i,origin,seals())==cfg
    pins=Pins(reader.net.embedding.weight,port)
    nets={v:restore(root,arm,i,k) for v,k in LINK.items()}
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
    interim=dict(questions=receipts,screen=digest(p/"result.json"),setup=ident,**table)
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
    predecessor=root/("v2inset"+arm+str(i))/"exam"
    assert papers["real_blank"]==read(predecessor/"next_real_blank.private")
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
