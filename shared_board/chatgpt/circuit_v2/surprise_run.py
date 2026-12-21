"""SURPRISE. Render each request and read the same writer's unrestricted proposal."""
import argparse
from pathlib import Path
import sys
import time
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from coda_fit import restore,digest,save,read,MODELS,ARMS,sig
from surprise_cases import cases,streams,SIZE,VARIANTS,DECODERS,grade
from daybook_cell import sample,TEMPERATURE
from notepad_desk import (Reading,scene,stimulus,picture,THRESHOLD,LIMIT,
                            fingerprint,replay,propose)
from notepad_train import proof

LOCK="a8c6e80e3a748ead819e5b01d7709d9cc88a45d004181f92a2b3b6a1f1ef2059"


def plan(h):
    rows,stamp=cases(h)
    assert sig(stamp)==LOCK and TEMPERATURE==.60 and LIMIT==12
    return rows[:SIZE]


def folder(h,a,i,l):
    return h/("v2surprise"+a+str(i))/l


def config(h,a,i,l):
    base=h/("v2coda"+a+str(i))
    cfg=read(base/"settings.json")
    info=read(base/l/"result.json")
    model=digest(base/l/"parameters.f32")
    assert model==info["trained"] and info["setup"]==sig([cfg,l])
    return dict(arm=a,seed=i,lesson=l,seal=LOCK,samples=SIZE,gate=THRESHOLD,limit=LIMIT,
         temperature=TEMPERATURE,original=sig(info),weights=model,course=sig(cfg),
         engine=str(torch.__version__), code={k:digest(Path(__file__).with_name(k+".py"))
           for k in ("surprise_run","surprise_cases","daybook_cell","notepad_desk",
                "notepad_cell","coda_fit","coda_cases","bookplate_world")})


def first(actor,atlas,r,message):
    # Geometry seed is independent of the text and intended route.
    g=scene(r,"write")
    env=Reading(atlas,g,message,"")
    twin=replay(env)
    twin.content="The page nobody has seen."
    twin.wish="Another field"
    twin.case.update(label="private")
    visible=env.frame()
    assert np.array_equal(visible,twin.frame())
    received=stimulus(env,actor)
    a=actor.desk.take(visible,actor.ready())
    b=actor.desk.take(twin.frame(),actor.ready())
    assert a.first==b.first and torch.equal(a.light,b.light)
    assert fingerprint(a.page)==fingerprint(b.page)
    return a,dict(image=picture(visible),observed=received,initial=a.first,
        menu=a.light.tolist(),history=fingerprint(a.page),identical=1)


def free(actor,h,rng):
    # No prompt, expected word, target or future token passed to this function.
    x=torch.tensor([[2]])
    out=[]
    for j in range(LIMIT):
        y,h=actor.net(x,h)
        z=y[0,-1]
        if j==0:
            start=proof(z.contiguous())
        if rng is None:
            k=int(z.masked_fill(~actor.port.mask,-torch.inf).argmax())
        else:
            k,rng=sample(z,rng,actor.port.mask)
        if k==3:
            break
        assert k>=8 and bool(actor.port.mask[k])
        out.extend("\n" if a==97 else chr(int(a)+32) for a in actor.port.output[k])
        x=torch.tensor([[k]])
    return "".join(out),bool(k==3),j+1,start


def trial(actor,atlas,r,seed,j):
    when=time.monotonic()
    rows={}
    text={}
    for mode in VARIANTS:
        obs,m=first(actor,atlas,r,r[mode])
        rows[mode]=m
        if mode=="cancel" or obs.first<0:
            continue
        language=obs.page.language
        starts=set()
        draw=[None]+[torch.Generator().manual_seed(s).get_state() for s in streams(seed,j)]
        for name,rng in zip(DECODERS,draw,strict=True):
            out,done,n,start=free(actor,replay(language),rng)
            if name=="greedy":
                assert (out,done)==propose(actor,replay(language))
            assert fingerprint(obs.page)==m["history"]
            starts.add(start)
            text[mode+"_"+name]=out
            rows[mode][name]=dict(used=n,**grade(r["hero"],out,done))
        assert len(starts)==1
        rows[mode]["first_scores"]=starts.pop()
    assert len({v["image"] for v in rows.values()})==len(VARIANTS)
    return dict(j=j,case=sig(r),visits=rows,seconds=time.monotonic()-when),text

def saved(p,cfg,j,response,text):
    q=p/("case%02d.json"%j)
    out=q.with_suffix(".private")
    save(out,text)
    save(q,dict(settings=sig(cfg),reply=digest(out),**response))


@torch.no_grad()
def run(h,a,i,l):
    _,actor,atlas,_,_,_,_=restore(h,a,i,l)
    cfg=config(h,a,i,l)
    p=folder(h,a,i,l)
    p.mkdir(parents=True,exist_ok=True)
    save(p/"settings.json",cfg)
    evidence={}
    for j,r in enumerate(plan(h)):
        q=p/("case%02d.json"%j)
        if not q.is_file():
            saved(p,cfg,j,*trial(actor,atlas,r,i,j))
        result=read(q)
        assert result["settings"]==sig(cfg) and result["case"]==sig(r)
        assert result["j"]==j and result["reply"]==digest(q.with_suffix(".private"))
        evidence[q.name]=digest(q)
        if (j+1)%4==0:
            print(a,i,l,j+1,flush=True)
    save(p/"result.json",dict(settings=sig(cfg),proof=evidence))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("lesson",choices=ARMS)
    args=cli.parse_args()
    run(args.root,args.arm,args.seed,args.lesson)
