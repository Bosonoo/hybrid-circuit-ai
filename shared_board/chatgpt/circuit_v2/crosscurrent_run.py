"""Record two distinct sources of charge. Never return the probes to the actor."""
from pathlib import Path
import argparse
import sys
import time
import torch
import numpy as np
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import selfread_run as s
from consult_cell import contacts,trigger,assemble,pack,split,wrap,strength,join_recent
from notepad_course import codes
from crosscurrent_cases import BRANCH,create,sig

LOCK="e83b93325b6386d28def60296b998e8ed1fe133707ecdae10a8f7bfc77748867"


def folder(root,arm,seed):
    return root/("v2crosscurrent"+arm+str(seed))


def settings(base,signature):
    return dict(source=s.settings(base,signature),set=LOCK,programs={k:s.digest(
        Path(__file__).with_name(k+".py")) for k in ("crosscurrent_cases","crosscurrent_run",
              "notepad_cell","wholeword_cell","notepad_course","relevance_cell")})


def oppose(a,b):
    x=a.double()
    y=b.double()
    return float(2*(-x*y).clamp_min(0.).sum()/(x.square().sum()+y.square().sum()).clamp_min(1e-20))


def align(a,b):
    return float(F.cosine_similarity(a.double().reshape(-1),b.double().reshape(-1),dim=0))


def packet(x):
    # All incoming and outgoing contacts, including boundary signals.
    # Lexical and body trajectories are reported separately, without text.
    result=[]
    for j,item in enumerate(x):
        a,b=item.chunk(2,-1)
        prev=x[j-1] if j else torch.zeros_like(x[0])
        p,q=prev.chunk(2,-1)
        result.append(dict(step=j,first=int(j==0),last=int(j==len(x)-1),
           lexical=float(a.norm()),response=float(b.norm()),signed=float(b.mean()),
           positive=float(b.clamp_min(0).mean()),negative=float((-b).clamp_min(0).mean()),
           prior=align(b,q),clash=oppose(b,q),jump=float((b-q).norm()),
           change=align(a,p),input_response=align(a,b)))
    return result


def reference(actor,word):
    ids=actor.port.encode(codes(word))
    assert len(ids)<s.STEPS
    z=actor.net.region.alphabet[[*ids,3]]
    return F.pad(z,(0,0,0,s.STEPS-len(z)))


def measure(body,raw,previous,file):
    # Mirror one entire native line, no artificial end markers within a word.
    core,bank=split(previous[:-1])
    ids,points=trigger(body.port,raw,file)
    _,current,features=contacts(body.body,torch.tensor([ids]),core)
    sites=assemble(features[0],points,0,body.region.alphabet)
    tag=torch.tensor([[float(file),float(not len(raw))]])
    field,keep,deposit=body.region.layers(pack(sites,torch.tensor([[len(sites)]])),tag)
    old,active=body.region.update(field,keep,deposit,tag,bank)
    signal=join_recent(active,tag,strength(active.read))
    meaning=torch.tensor([list(body.port.encode(raw))] if len(raw) else [[0]],dtype=torch.long)
    result,new=body.context.advance(old,signal,meaning,previous[-1][0])
    represented=wrap(current,active)+((new,),)
    expected,next_=body.scan(raw,previous,file)
    assert torch.equal(result[0].softmax(-1),expected)
    assert len(represented)==len(next_)
    assert all(torch.equal(l,r) for old0,new0 in zip(represented,next_,strict=True)
               for l,r in zip(old0,new0,strict=True))
    held=keep[...,None]*bank.bank
    assert torch.equal(held+deposit,active.bank)
    def magnitude(x):
        return float(strength(x).mean()*5.)
    data=dict(oppose=oppose(bank.bank,deposit),held_opposition=oppose(held,deposit),
        incoming=float(deposit.norm()),before=float(bank.bank.norm()),retained=float(held.norm()),
        hold=float(keep.mean()),after=float(active.bank.norm()),delta=float((active.bank-bank.bank).norm()),
        joint=align(bank.bank,deposit),drift=align(bank.read,active.read),
        signed=float(active.read.mean()),energy=magnitude(active.read),prior_energy=magnitude(bank.read),
        dip=magnitude(bank.read)-magnitude(active.read),write=float((1.-keep).sum()),
        max_write=float((1.-keep).max()),context=float((new-previous[-1][0]).norm()),
        activation=float(active.speech[0]),symbols=len(ids),word_count=len(sites))
    return expected,next_,active.read,data,packet(features[0])


def draw(actor,atlas,r,k,doc,visible,light=False):
    spec=s.scene(r,k)
    raw=s.visible(actor,atlas,spec,visible,light)
    if not light:
        rgb=s.Reading(atlas,spec,visible,doc,cursor=None).frame()
        assert np.array_equal(s.line(actor.w,rgb,68),raw)
        return raw,s.picture(rgb)
    # Verify that a real page with the same owner question would give the
    # observed paper. File activation here belongs entirely to the examiner.
    scene=s.Reading(atlas,spec,r[k],visible,cursor=None)
    scene.x,scene.y=scene.tiles[scene.labels.index(2)]
    scene.step(np.array([0.,0.,1.]))
    scene.step(np.zeros(3))
    assert scene.viewing and not scene.down
    from notepad_cell import read_page
    rgb=scene.frame()
    assert np.array_equal(read_page(actor.w,rgb),raw)
    return raw,s.picture(rgb)


def answers(actor,h,a,b):
    probe=s.confidence(actor,h,a)
    assert probe["exact"]==int(probe["answer"]==sig(a) and probe["stop"])
    return dict(**probe,new=int(probe["answer"]==sig(b) and probe["stop"]))


def examine(actor,atlas,r,k,text,page,live,doc,other):
    raw,digest=draw(actor,atlas,r,k,doc,text,page)
    prob,h,z,trace,contacts0=measure(actor.net,raw,live,page)
    old=r["origin"]
    new=r["new"]
    # Signed spelling comparisons and grade use privileged names only here,
    # after a full step and the raw proposal independent of either label.
    selection=s.choice(prob)
    guess=answers(actor,h,old,new)
    if not page:
        assert digest==s.picture(s.Reading(atlas,s.scene(r,k),text,other,cursor=None).frame())
    return h,dict(**trace,image=digest,visible=int(page),old_cos=align(z,reference(actor,old)),
           new_cos=align(z,reference(actor,new)),proposal=selection,prob=prob.tolist(),
           answer=guess,contacts=contacts0)


def encounter(p,actor,atlas,item,meta,at,paper):
    if p.exists():
        assert s.read(p)["meta"]==meta
        return s.digest(p)
    t=time.monotonic()
    history={}
    before={}
    if at is not None:
        initial=at[0].language
        prior=s.fingerprint(at[0])
        before=answers(actor,initial,item["origin"],item["new"])
        original=paper
        replacement=item["new"]
        old_image=set()
        for arm in BRANCH:
            live=initial
            marks={}
            if item["notice"][arm]:
                live,marks["notice"]=examine(actor,atlas,item,"edit",item["notice"][arm],
                    False,live,original,replacement)
            live,marks["question"]=examine(actor,atlas,item,"check",item["check"],False,
                    live,original,replacement)
            old_image.add(marks["question"]["image"])
            for tag,visible in (("paper",original),("alternate",replacement)):
                if not visible:
                    continue
                _,marks[tag]=examine(actor,atlas,item,"check",visible,True,live,original,replacement)
            assert prior==s.fingerprint(at[0])
            history[arm]=marks
        assert len(old_image)==1
    s.save(p,dict(meta=meta,baseline=before,branches=history,seconds=time.monotonic()-t))
    return s.digest(p)


@torch.no_grad()
def run(root,arm,i):
    home,actor,bank,cfg,trained,exam,_=s.load_actor(root,arm,i,s.VARIANT)
    past=home/"desk"
    base=s.inputs(cfg,trained,s.VARIANT)
    assert s.read(past/"settings.json")==base
    assert s.digest(past/"result.json")==s.read(past/"restart.json")["result"]
    frozen,stamp=s.cases()
    assert exam==frozen
    test,seal=create(frozen)
    assert seal==LOCK
    out=folder(root,arm,i)
    out.mkdir(exist_ok=True)
    setup=settings(base,stamp)
    s.save(out/"settings.json",setup)
    proofs={}
    for p in s.EXAMS:
        for j,r in enumerate(frozen[p]):
            key=p+str(j)
            at,text,proof,good=s.load_prior(past/p,actor,bank,base,r)
            meta=dict(setup=sig(setup),receipt=proof,eligible=good,panel=p,j=j,
                      item=sig(test[p][j]),paper=sig(text))
            proofs[key]=encounter(out/(key+".json"),actor,bank,test[p][j],meta,at,text)
            if j%6==5:
                print(arm,i,p,j+1,flush=True)
    s.save(out/"result.json",dict(setup=sig(setup),proofs=proofs))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=s.MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    run(a.root,a.arm,a.seed)
