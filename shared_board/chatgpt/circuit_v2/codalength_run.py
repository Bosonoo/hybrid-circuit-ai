"""CODALENGTH. Examiner-only relocation of phrase currents at one printed opening."""
import argparse
import sys
import time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from coda_fit import restore,ARMS,SEAL,MODELS,sig,digest,save,read
from notepad_cell import DeskRegion,split,wrap,trigger,contacts,assemble,pack,STEPS
from notepad_course import visible,codes
from notepad_desk import scene,propose,THRESHOLD
from coda_cases import COUNTS

MODES=("same","later","early","stop")
PRACTICE=3


def move(value,mix,amount):
    assert amount in (-1,0,1)
    if amount==0:
        return value,mix
    k=PRACTICE
    v=value.clone()
    w=mix.clone()
    if amount==1:
        v[:,k+1:]=value[:,k:-1]
        w[:,k+1:]=mix[:,k:-1]
        w[:,k]=0.
    else:
        v[:,k-1:-1]=value[:,k:]
        w[:,k-1:-1]=mix[:,k:]
        w[:,-1]=0.
    return v,w


def decide(before,alphabet):
    scores=(before[0]*alphabet[3]).mean(-1)
    return scores,int(scores[PRACTICE+1]>scores[PRACTICE])


def inspect(actor,raw):
    # Recompute the same first scan, stopping just before the two final projections.
    net=actor.net
    p=net.region
    x,marks=trigger(net.port,raw,False)
    _,_,tap=contacts(net.body,torch.tensor([[0,*x]]),net.body.initial(1))
    a=assemble(tap[0],marks,1,p.alphabet)
    tag=a.new_zeros(1,2)
    args=p.layers(pack(a,torch.tensor([[len(a)]])),tag)
    old,m=DeskRegion.update(p,*args,tag,p.rest(1))
    v=p.phrase(m.recent).reshape_as(m.read).tanh()
    w=p.mix(m.recent).tanh().unsqueeze(-1)
    probs,history=net.scan(raw,(),False)
    _,real=split(history)
    assert torch.equal(probs,old[0].softmax(-1)) and torch.equal(real.bank,m.bank)
    assert torch.equal(real.read,m.read+w*(v-m.read))
    choice=int(probs.argmax()) if float(probs.max())>=THRESHOLD else 2
    return choice,history,m,v,w


def spell(actor,history,stored,v,w):
    after=stored._replace(read=stored.read+w*(v-stored.read))
    return propose(actor,wrap(history[:-1],after))


def opening(actor,bank,row):
    raw=visible(actor,bank,scene(row,"write"),row["write"],False)
    choice,history,m,v,w=inspect(actor,raw)
    signs=actor.net.region.alphabet
    strength,advance=decide(m.read,signs)
    outputs={j:spell(actor,history,m,*move(v,w,j)) for j in (0,1,-1)}
    assert outputs[0]==propose(actor,history)
    # Only the scorer sees target pieces and the boundary below.
    name=row["hero"]
    full=row["start"]
    length=len(actor.port.encode(codes(name)))
    assert length in (3,4)
    gold=list(actor.port.encode(codes(full)))+[3]
    assert len(gold)<=STEPS
    total=len(gold)
    goal=signs[torch.tensor(gold)]
    raw_margin=(m.read[0,:length]*goal[:length]).min(-1).values
    results={}
    for key,offset in zip(MODES,(0,1,-1,advance),strict=True):
        val,mix=move(v,w,offset)
        current=m.read+mix*(val-m.read)
        margin=(current[0,:total]*goal).min(-1).values
        out,done=outputs[offset]
        exact=int(done and out==full)
        results[key]=dict(offset=offset,exact=exact,ready=exact*int(choice==0),
                  name=int(out.startswith(name+" ")),phrase=int(done and out.endswith(full[len(name):])),
                  stop=int(done),target_signs=int((margin>0).all()),last=float(margin[length-1]),
                  suffix=float(margin[length:].min()),first=float(margin[length]),text=sig(out))
    state=dict(route=choice,length=length,boundary=advance+3,correct_boundary=int(advance+3==length),
             raw_name=int((raw_margin>0).all()),third=float(strength[3]),fourth=float(strength[4]),
             final=float(raw_margin[-1]),gate_old=float(w[0,3,0]),gate_next=float(w[0,4,0]),
             saved=int(outputs[0][1]))
    return state,results


def target(root,arm,i):
    return root/("v2codalength"+arm+str(i))


def setup(arm,i,lesson,previous,trained):
    return dict(actor=arm,seed=i,course=lesson,previous=sig(previous),
             trained=sig(trained),protocol=digest(Path(__file__)),test=SEAL,ref=PRACTICE,
             length=STEPS,interventions=list(MODES),threshold=THRESHOLD)


@torch.no_grad()
def run(root,arm,i):
    out=target(root,arm,i)
    out.mkdir(exist_ok=True)
    for a in ARMS:
        home,actor,bank,base,trained,tests,_=restore(root,arm,i,a)
        cfg=setup(arm,i,a,base,trained)
        dest=out/(a+".json")
        if dest.exists():
            assert read(dest)["setup"]==cfg
            continue
        t=time.monotonic()
        panels={}
        for stage,records in tests.items():
            assert len(records)==COUNTS[stage]
            rows=[]
            for j,r in enumerate(records):
                assert j==r["index"]
                state,modes=opening(actor,bank,r)
                rows.append(dict(case=j,initial=state,reads=modes))
            panels[stage]=rows
            print(arm,i,a,stage,len(rows),[sum(r["reads"][k]["exact"] for r in rows)
                       for k in MODES],flush=True)
        save(dest,dict(setup=cfg,panels=panels,seconds=time.monotonic()-t))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    args=cli.parse_args()
    run(args.root,args.arm,args.seed)
