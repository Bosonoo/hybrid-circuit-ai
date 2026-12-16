"""R3MEP. Serial physical observations, no teacher signals in a decision."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from mep_model import CODE,TAGS,Editor,BANK,ROWS,packed
from mep_fit import store,checksum,signature,OUT,HOME
from mep_world import (SALT,TEST,KIND,AT,CHARS,sequence,consequences,World)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def trained(tag,code=CODE,model=Editor):
    net=model(tag[0])
    net.load_state_dict(torch.load(HOME/code/(tag+".pt"),map_location="cpu",weights_only=True))
    proof=load(OUT/code/(tag+"_fit.json"))
    assert proof["tag"]==tag and proof["model"]==checksum(net)
    return net.eval().requires_grad_(False)


PAGES=(*KIND,"none","two","four","sham","exchange","swapped","reset")


def materials(salt,n=TEST):
    sets={}
    for k in PAGES:
        if k in ("exchange","swapped","reset"):
            sets[k]=sets["away"]
            continue
        style=k if k in KIND else "away"
        trials={"none":0,"two":2,"four":4}.get(k,1)
        data,other,y,word=sequence(salt,n,style,shots=trials,sham=k=="sham",witness=True)
        proof=signature(*data,other,y,word)
        sets[k]=(data,other,y,word,proof)
    return sets


def decode(q):
    # Voltage of the actual condensed word contact. Never feed this
    # diagnostic or the correct spelling to the model.
    d=q.unflatten(-1,(CHARS,6))
    level=d[...,0]
    keep=level>.5*level.amax(-1,keepdim=True)
    return (d[...,1:].gt(0)*(2**torch.arange(5))).sum(-1)*keep


def flatten(x):
    return "x"+"".join(str(v) for v in x.long().reshape(-1).tolist())


def variation(v):
    a=v.reshape(-1,v.shape[-1]).double()
    a=a-a.mean(0)
    x=torch.linalg.svdvals(a).square()
    mass=x.sum().clamp_min(1.e-12)
    weights=x/mass
    rank=(-weights*weights.clamp_min(1.e-16).log()).sum().exp()
    return [round(float(v),6) for v in (a.square().mean().sqrt(),rank)]


def future(net,arm,z,q,meanings,frames):
    branch=net.predict(z,q)
    old,new=net.target(q.present),net.target(q.alternative)
    if arm=="H":
        choices=branch[...,6:].mean(-1)-branch[...,:6].mean(-1)
    else:
        choices=(branch*(new-old)[...,None,None,:]).sum(-1)
    outcome,_,_,_=consequences(frames,meanings)
    effect=outcome.ne(q.present[...,None,None,:]).any(-1)
    ok=(choices>0)==effect
    shift=((choices.roll(1,-2)>0)==effect)
    return ok,shift,branch


def intervene(memory,mode,t,donor):
    if mode=="exchange" and t==AT[0]:
        # Only the rows laid down in tool A have fired so far.
        return memory[donor]
    if mode=="reset" and t==AT[2]:
        return torch.zeros_like(memory)
    return memory


def test(net,arm,mode,material):
    w,other,foil,verb,proof=material
    count=len(verb)
    donor=torch.arange(count)^1
    before=net.initial(count)
    decisions=[]
    binary=[]
    literal=[]
    states=[]
    checks=[]
    altered=()
    for t in range(w.text.shape[1]):
        camera=w.frames[:,t]
        if mode=="swapped" and t<AT[0]:
            camera=camera[donor]
        before=intervene(before,mode,t,donor)
        state,answer,q=net.step(before,w.text[:,t],camera)
        if t in AT:
            assert torch.equal(state,before)
            if mode=="away" and t==AT[-1]:
                # Exact state restore at the return. Derive both the
                # assistant action and every predicted consequence twice.
                image=before.contiguous().numpy().tobytes()
                revived=torch.frombuffer(bytearray(image),dtype=state.dtype).view_as(state)
                same,again,other_q=net.step(revived,w.text[:,t],camera)
                assert torch.equal(same,state)
                assert all(torch.equal(a,b) for a,b in zip(answer,again))
                assert torch.equal(net.predict(answer.thought,q),net.predict(again.thought,other_q))
                altered=(len(image)//count,signature(same,again.logits))
            decisions.append(answer.logits.argmax(-1))
            binary.append(1+answer.logits[:,:,1:].argmax(-1))
            literal.append(decode(q.word).eq(verb[:,None]).all(-1))
            states.append(answer.thought)
            checks.append(q)
        before=state
    # A second, independently taught word after the return, unseen as a
    # question in the demonstration. Do not feed its answer back either.
    same,last,_=net.step(before,other,w.frames[:,-1])
    assert torch.equal(same,before)
    out=dict(proof=proof,actions=flatten(torch.cat(decisions,1)),
             forced=flatten(torch.cat(binary,1)),letters=flatten(torch.cat(literal,1)),
             alternate=flatten(last.logits.argmax(-1)),bank=signature(before))
    if mode=="away":
        z=torch.cat(states,1)
        inp=type(q)(*(torch.cat(v,1) for v in zip(*checks,strict=True)))
        hit,shuffled,latent=future(net,arm,z,inp,w.goal,w.frames[:,AT])
        out.update(snapshot=altered,effect=flatten(hit),wrong=flatten(shuffled),
             dispersion=dict(visual=variation(before[:,:,124:136][before[:,:,-1]>0]),
                             control=variation(z),projected=variation(latent)))
    return out


def latency(net,w):
    # Single-visitor CPU. Warm up and exclude setup, input creation and grading.
    past=net.initial(1)
    rows=[]
    for k in range(6):
        for t in range(w.text.shape[1]):
            text,frame=w.text[k:k+1,t],w.frames[k:k+1,t]
            start=time.perf_counter_ns()
            past,_,_=net.step(past,text,frame)
            dt=time.perf_counter_ns()-start
            if k>0:
                rows.append(dt)
    return rows


@torch.inference_mode()
def run(tag,decks,code=CODE,model=Editor):
    net=trained(tag,code,model)
    stamp=checksum(net)
    begin=time.time()
    doc={str(s):{k:test(net,tag[1],k,m) for k,m in items.items()} for s,items in decks.items()}
    timing=latency(net,next(iter(decks.values()))["away"][0])
    assert checksum(net)==stamp
    store(OUT/code/(tag+"_test.json"),dict(tag=tag,model=stamp,started=int(begin),
          ended=int(time.time()),latency_ns=timing,panels=doc))
    print(tag,round(time.time()-begin,2),"seconds",flush=True)


def main(tags=TAGS,code=CODE,salts=SALT,model=Editor):
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",choices=tags,nargs="+",default=tags)
    opts=cli.parse_args()
    decks={s:materials(s) for s in salts}
    for tag in opts.jobs:
        run(tag,decks,code,model)


if __name__=="__main__":
    main()
