"""INSETR. Change the practice combinations and preserve the INSET step and random order."""
import argparse
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inset_fit as parent
from inset_fit import (read,make,prepared,fit,signature,parity,digest,store,Pins,BODIES,COUNT,
                       DIGITS,sheets,ascii_light,Writing)
from insetr_cases import (editions,seals,CONDITIONS,BOTH,FIT)
from insetr_screen import (screen,crossed,conclusions)
from wholeword_run import save

LOCK="0b584b642b9f91b5414e09bdec4eb38315374bccf27bacbe973fcf236cd7013e"


def folder(h,a,i):
    return h/("v2insetr"+a+str(i))


def config(h,a,i,source,deck):
    old=parent.folder(h,a,i)
    base=parent.config(a,i,source)
    assert signature(deck)==LOCK and signature(base)==read(old/"result.json")["locked"]
    assert read(old/"settings.json")==base
    return dict(arm=a,seed=i,old=signature(base),proof=digest(old/"result.json"),material=deck,
         initial=base["initial"],total=base["total"],weights=base["weights"],value=base["live"],
         lr=base["lr"],steps=base["steps"],batch=base["batch"],torch=base["torch"],parent=base["parent"],
         code={k:digest(Path(__file__).with_name(k+".py")) for k in
            ("insetr_fit","insetr_screen","insetr_cases","inset_body","inset_cell","inset_fit","inset_measure")})


def address(h,a,i,v):
    if v=="old":
        return parent.folder(h,a,i),"real"
    assert v in FIT
    return folder(h,a,i)/v,("swapped" if v=="exchanged" else "real")


def restore(h,a,i,v):
    sub,kind=address(h,a,i,v)
    return parent.restore(sub,read(sub/"settings.json"),kind)


def setup(p,q,v):
    return dict(arm=p["arm"],parent=signature(p),initial=p["initial"],lr=p["lr"],seed=p["seed"],
           beta1=q["beta1"],beta2=q["beta2"],l2=q["l2"],clip=q["clip"],
           course=p["material"]["training"][v],style=v,batch=p["batch"],steps=p["steps"])


def prepare_rows(pin,train):
    optical=sheets([pin.encode(ascii_light("" if r["blank"] else r["page"])) for r in train])
    quests={q:pin.encode(ascii_light(q)).x for q in sorted(set(r["query"] for r in train))}
    questions=torch.stack([quests[r["query"]] for r in train])
    labels=torch.zeros(COUNT,DIGITS,dtype=torch.long)
    for j,r in enumerate(train):
        if r["target"]:
            text=pin.lexeme(ascii_light(r["target"]))+[3]
            assert len(text)<=DIGITS
            labels[j,:len(text)]=torch.tensor(text)
    release=torch.tensor([r["release"] for r in train])
    return optical.x,optical.pieces,questions,labels,release



@torch.no_grad()
def inspect(net,pin,port,d,f):
    seen=screen(net,pin,port,d)
    later=screen(net,pin,port,f)
    overlap=crossed(net,pin,port,f)
    return dict(earlier=seen,later=later,crossed=overlap)


def run(h,a,i):
    old=parent.folder(h,a,i)
    p=folder(h,a,i)
    old_cfg=read(old/"settings.json")
    deck=seals()
    reader,port,source=prepared(h,a,i,"fade")
    cfg=config(h,a,i,source,deck)
    p.mkdir(exist_ok=True)
    save(p/"settings.json",cfg)
    train,dev,fresh=editions()
    pin=Pins(reader.net.embedding.weight,port)
    order=("old",*(FIT if i%2 else FIT[::-1]))
    tests={}
    proofs={}
    for v in order:
        sub,arm=address(h,a,i,v)
        if v!="old":
            sub.mkdir(exist_ok=True)
            params=setup(cfg,old_cfg,v)
            save(sub/"settings.json",params)
            if not (sub/(arm+".json")).exists():
                fit(sub,params,prepare_rows(pin,train[v]),arm)
        head=restore(h,a,i,v)
        active=parity(reader,port,pin,head)
        result=p/(v+".json")
        mark=digest(sub/(arm+".json"))
        if not result.exists():
            record=inspect(head,pin,port,dev,fresh)
            store(result,dict(data=record,settings=signature(cfg),training=mark,parity=active))
        measured=read(result)
        assert measured["settings"]==signature(cfg) and measured["parity"]==active and measured["training"]==mark
        tests[v]=measured["data"]
        if v=="old" and (old/"exam"/"screen.json").is_file():
            assert tests[v]["earlier"]==read(old/"exam"/"screen.json")["screen"]["real"]
        proofs[v]=digest(result)
        for label in ("earlier","later"):
            print(a,i,v,label,sum(x["complete"] for x in tests[v][label]["pairs"]),flush=True)
    z=conclusions(tests)
    save(p/"result.json",dict(version=signature(cfg),records=proofs,**z))
    print(a,i,z["verdict"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=BODIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
