"""R3X. Identical histories in pairs except for the early or late clue."""
import argparse
from collections import namedtuple
from itertools import product
from pathlib import Path
import re
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from overlap_world import TEXT,Dialogue,sample,prefix,Cards,unique,fingerprint,Packet
from overlap import CODE,create,think,beat,OUT,checksum
from overlap_train import settings,save

N=128
SALTS=(719483,218237)
PROBES=(0,32)
NOVEL={
    **TEXT,
    "go":("{} leads straight to {}.","now {} points to {}.","from {} go straight to {}.",
          "kindly go from {} to {}."),
    "back":("{} directly follows {}.","{} comes right after {}.","to {} please go from {}.",
            "kindly go to {} from {}."),
    "plus":("{} also leads straight to {}.","now {} also points to {}.",
            "from {} also go straight to {}.","kindly also go from {} to {}."),
    "other":("{} also directly follows {}.","{} also comes right after {}.",
             "to {} also go straight from {}.","kindly also go to {} from {}."),
    "ignore":("ignore both {} and {}.","do not link {} with {}.","never mind both {} and {}.",
              "please skip {} and {}.","imagine {} points to {}.","suppose {} comes after {}."),
    "begin":("kindly consider {}.","now begin with {}.","take this clue {}.","please start with {}."),
    "join":("and now {}.","combine that with {}.","also consider this {}.","add this clue {}."),
    "change":("instead please follow {}.","now switch to {}.","forget that and just follow {}.",
              "replace that with {}."),
    "single":("kindly follow {}.","please find {}.","can you find {}?","trace it from {}."),
}
World=namedtuple("World","story noise second same change point other label drawing visuals choices delay early proof")


def separate(a,b):
    def group(forms):
        lines=[s for k,v in forms.items() if k!="show" for s in v]
        return {tuple(re.findall(r"[a-z']+",s.format("zzz","qqq"))) for s in lines}
    left,right=group(a),group(b)
    assert not left & right
    return len(left),len(right)


def exam(book,salt,depth,delay,early,n=N):
    r=np.random.default_rng([salt,depth])
    case=np.random.default_rng([salt,depth,11943])
    cards=Cards("cpu",salt+139*depth,True)
    names=sample(r,n,16,book.n)
    index=np.arange(n)
    form=cards.world.motifs[unique(r,len(cards.world.motifs),n)]
    raw,teach=prefix(r,book,names,depth)
    filler=book.code(r,"ignore",names[index[:,None],3+r.integers(3,size=(n,8))],
                     np.repeat(names[:,15:16],8,1))
    # In one twin switch only the early noun, in the other panel only
    # the late noun. The target is the sole common endpoint.
    exclude=case.integers(2,size=n)
    fixed=np.full(n,2)
    direction=case.integers(3,size=n)
    dest=names[index,direction+6*case.integers(2,size=n)]
    replace=book.code(r,"change",dest)
    status=r.bit_generator.state
    def proposal(which):
        a,b=(which,fixed) if early else (fixed,which)
        before=book.code(r,"begin",names[index,3+a])
        later=book.code(r,"join",names[index,3+b])
        again=book.code(r,"join",names[index,3+a])
        correct=3-a-b
        assert ((correct!=a)&(correct!=b)&(a!=b)).all()
        assert (correct==1-which).all()
        return before,later,again,correct,a
    x=proposal(exclude)
    r.bit_generator.state=status
    y=proposal(1-exclude)
    first,second,same,answer,initial=[np.concatenate((a,b)) for a,b in zip(x,y,strict=True)]
    marks=torch.full((n,raw.shape[1]+10),-1,dtype=torch.long)
    marks[:,:3]=torch.from_numpy(teach)
    frames,where=cards.draw(form,marks)
    duplicate=lambda z:torch.cat((z,z),0)
    def packet(words,pixels):
        return Packet(book.end[words],book.letters[words],duplicate(pixels))
    rows=np.concatenate([np.tile(raw,(2,1)),first[:,None]],1)
    l=rows.shape[1]
    story=packet(rows,frames[:,:l])
    gap=1 if delay==0 else 8
    noise=packet(np.tile(filler[:,:gap],(2,1)),frames[:,l:l+gap])
    cue=packet(second[:,None],frames[:,-1:])
    ambiguous=packet(same[:,None],frames[:,-1:])
    redirect=packet(np.tile(replace[:,None],(2,1)),frames[:,-1:])
    language=torch.cat((story.tokens,noise.tokens,cue.tokens),1)
    difference=(language[:n]!=language[n:]).any(-1).sum((1,2))
    assert difference.eq(1).all()
    assert torch.equal(story.tokens[:n],story.tokens[n:])==bool(not early)
    assert torch.equal(cue.tokens[:n],cue.tokens[n:])==bool(early)
    idx=torch.arange(2*n)
    pic=duplicate(where[:,-1])
    point=pic[idx,answer]
    assert (point!=point.roll(n)).all()
    replace_goal=pic[idx,np.tile(direction,2)]
    drawing=duplicate(form)[idx,answer]
    visual=duplicate(book.spelling[names[:,:3]])
    label=visual[idx,answer]
    targets=torch.from_numpy(np.stack((initial,answer),1))
    proof=fingerprint((*story,*noise,*cue,*ambiguous,*redirect,point,replace_goal,label,
                       drawing,visual,targets))
    return World(story,noise,cue,ambiguous,redirect,point,replace_goal,label,drawing,visual,
                 targets,delay,early,proof)


def frequencies(model,state,names):
    pads=F.pad(names,(0,9))
    address=model.terminals(pads)
    amount=(address @ state.charge.unsqueeze(-1)).squeeze(-1).mean(1)
    return amount


def measure(model,w,dev,width=64):
    n=len(w.point)//2
    observed={}
    currents=[]
    drift=[]
    for j in range(0,n,width):
        k=torch.arange(j,min(n,j+width))
        p=torch.cat((k,k+n))
        packet=lambda x:Packet(*(v[p].to(dev) for v in x))
        key=w.point[p].to(dev)
        held=model.observe(packet(w.story))
        silent=think(held,w.delay)
        state=model.observe(packet(w.noise),silent)
        if not w.early:
            assert torch.allclose(state.charge[:len(k)],state.charge[len(k):],atol=.0001)
        command=packet(w.second)
        finish=model.observe(command,state)
        done=think(finish,8)
        point=lambda st:model.output(st).point.argmax(-1)
        asked=point(done)
        score=dict(point=asked==key,rejected=asked==3,short=point(beat(finish))==key)
        flick=state._replace(charge=state.charge.roll(len(k),0))
        gone=state._replace(charge=torch.zeros_like(state.charge))
        swapped=model(command,flick,8)[0].point.argmax(-1)
        erased=model(command,gone,8)[0].point.argmax(-1)
        score["donor"]=swapped==key.roll(len(k))
        score["erased"]=erased==key
        empty=command._replace(pixels=torch.zeros_like(command.pixels))
        drawn=model(empty,state,8)[0]
        score["name"]=(drawn.reverse.argmax(-1)==w.label[p].to(dev)).all(-1)
        score["draw"]=(drawn.pen.argmax(-1)==w.drawing[p].to(dev)).all(-1)
        score["ambiguity"]=model(packet(w.same),state,8)[0].point.argmax(-1)==3
        score["replace"]=model(packet(w.change),state,8)[0].point.argmax(-1)==w.other[p].to(dev)
        score["all"]=torch.stack([score[q] for q in ("point","name","draw","ambiguity","replace")]).all(0)
        # Privileged interpretation of row occupancy for diagnostics only,
        # after the model has made all of its trial decisions.
        names=w.visuals[p].to(dev)
        first,correct=w.choices[p].to(dev).unbind(1)
        idx=torch.arange(len(p),device=dev)
        other=3-first-correct
        v,z=[frequencies(model,a,names) for a in (state,done)]
        score["split"]=(v[idx,correct]>=.15)&(v[idx,other]>=.15)
        cur=torch.stack([f[idx,y] for f in (v,z) for y in (correct,other,first)],1)
        currents.append(cur)
        drift.append((finish.charge.sum(-1)-done.charge.sum(-1)).abs().amax())
        for name,value in score.items():
            observed.setdefault(name,[]).append(value.view(2,len(k)))
    bits={k:"".join(map(str,torch.cat(t,1).int().reshape(-1).tolist())) for k,t in observed.items()}
    mass=float(torch.stack(drift).max())
    assert mass<.0001
    return dict(bits=bits,mean=torch.cat(currents).mean(0).tolist(),drift=mass)


@torch.inference_mode()
def run(tags,dev,code=CODE,factory=create,salts=SALTS,forms=(TEXT,NOVEL)):
    for i,a in enumerate(forms):
        for b in forms[i+1:]:
            print("wording groups",separate(a,b))
    models={tag:factory(tag,dev) for tag in tags}
    docs={tag:dict(tag=tag,worlds=N,checksum=checksum(v.control),panels=[]) for tag,v in models.items()}
    for fresh,grammar in enumerate(forms):
        book=Dialogue("cpu",True,grammar)
        for salt,d,gap,early in product(salts,(1,4),PROBES,(True,False)):
            problem=exam(book,salt,d,gap,early)
            for tag,model in models.items():
                result=measure(model,problem,dev)
                docs[tag]["panels"].append(dict(salt=salt,fresh=fresh,depth=d,gap=gap,early=early,
                                               test=problem.proof,**result))
                save(OUT/code/(tag+"_test.json"),docs[tag])
            if not early:
                print("checked",fresh,salt,d,gap,flush=True)


@torch.inference_mode()
def check(dev):
    print("reserved inputs",separate(TEXT,NOVEL))
    torch.manual_seed(44103)
    net=create("CPE1",dev,True).eval()
    for grammar in (TEXT,NOVEL):
        book=Dialogue("cpu",True,grammar)
        for d,gap,first in product((1,4),PROBES,(True,False)):
            task=exam(book,17461,d,gap,first,n=4)
            result=measure(net,task,dev,width=2)
            assert all(len(v)==8 for v in result["bits"].values())
        print("input identity, order, shape and numerical checks passed")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+")
    cli.add_argument("--check",action="store_true")
    op=cli.parse_args()
    settings()
    if op.check:
        check(op.device)
    if op.jobs:
        run(op.jobs,op.device)
