"""A1. Use complete replies to learn which letters matter to the key."""
from pathlib import Path
import argparse
import sys
import hashlib
from functools import partial

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import WORK,load_json,Q,words
from project import Spoken
from train import setup
from assemble import digest
from social_fit import fit,check,practice,joint
from varied_fit import loss as prior_loss,scale
from guest_model import initial,Guests
from guest_lesson import People,T,B
from guest_book import KNOWN,EMPTY,ACK,held

BLOCK = ("guest","chat","guest","mix","guest","links","guest","chat","guest","mix")
STEPS = 10800
RATE = .00115


def addition(net,prior,meta):
    old = {k:v for k,v in net.state_dict().items() if not k.startswith("directions.")}
    assert digest(old)==prior["model_hash"]
    added = sum(x.numel() for x in net.directions.parameters())
    assert meta["total"]==prior["total"]+added
    meta.update(model_parent=prior["model_hash"],added=added,blocked=net.directions.blocked)


def loss(net,mode,b):
    if mode!="guest":
        return prior_loss(net,mode,b)
    data,locations = b
    fixed = net.physical()
    hearing = joint(net,data[:,:,:Q],fixed)[0]
    gold = data[:,:,Q:].flatten(0,1)
    lp = net.logprob(hearing,gold,fixed)
    terms = -(lp*gold[...,0].ne(0)).sum(1).view(B,T)
    main = terms.gather(1,locations)
    # Keep every token and every reply. Half the scheduled new events
    # are answers, including the unknown. No choice within them is given.
    return .34*terms.mean()+.70*main.mean()+.86*main[:,main.shape[1]//2:].mean()


def speed(k):
    if k.startswith("directions."):
        return 2.25
    if k.startswith(("focus.","plastic.")):
        return 1.04
    return .69*scale(k)


def pairs(c,x,active):
    # Reconstruct the practice stories from their actual codes. Each
    # person can be introduced only once plus a single correction.
    def read(code):
        return [c.pool[j] for j in code if j>1]
    half = len(active)//2
    memory = {}
    for place in active[:half]:
        q,a = read(x[place,:Q]),read(x[place,Q:])
        unknown = [w for w in q if w.lower() not in c.inp and len(w)==8 and w.istitle()]
        person,pet = unknown
        assert not held(person) and not held(pet)
        memory[person] = pet
        assert a==words(ACK)
    assert len(memory)==half-1
    absent = 0
    covered = set()
    for place in active[half:]:
        q,a = read(x[place,:Q]),read(x[place,Q:])
        present = [w for w in q if w in memory]
        if not present:
            absent += 1
            assert a==words(EMPTY)
        else:
            person, = present
            assert a==words(KNOWN.format(v=memory[person]))
            covered.add(person)
    assert covered==set(memory) and absent==1


def verify(ds,c,device,source,blocked):
    loader = partial(initial,blocked=blocked)
    for s in range(1,4):
        for j in (0,352,4143,9330):
            x,at = ds.make(j,s)
            for row,ix in zip(x,at):
                pairs(c,row,ix)
            a,b = [hashlib.blake2b() for _ in range(2)]
            ds.sample("guest",j,s,a)
            ds.sample("guest",j,s,b)
            assert a.hexdigest()==b.hexdigest()
    check(ds.old,c,device,source,loader,Guests,prior_loss)
    for a in "CG":
        net,old = practice(a+"1",c,device,source,loader)
        meta = dict(total=sum(v.numel() for v in net.parameters()))
        addition(net,old,meta)
        pack = ds.sample("guest",9325,1,hashlib.blake2b())
        y = loss(net,"guest",pack)
        assert y.isfinite()
        y.backward()
        for k,v in net.directions.named_parameters():
            assert v.grad is not None and v.grad.isfinite().all() and v.grad.abs().max()>0,k
        with torch.inference_mode():
            system = Guests(net.eval(),c)
            data = pack[0][:8,:,:Q]
            trial = joint(net,data,system.fixed,hard=True)[0]
            state = net.start(len(data))
            for j in range(data.shape[1]):
                t,_ = net.listen_once(data[:,j:j+1],state,None,system.fixed,system.command_fixed,
                                      system.ink_fixed,None,None,system.params)
                for x,b in ((t.context,trial.context[j::T]),(t.spelling,trial.spelling[j::T]),
                            (t.key,trial.key[:,:,j:j+1]),(t.write,trial.write[:,:,j:j+1])):
                    torch.testing.assert_close(x,b,atol=.0018,rtol=.001)
                state = t.state
        print(a,"blocked",blocked,"added",meta["added"],"new lesson, gradients and online agreement")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--source",default="Q1R")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--blocked",action="store_true")
    a = ap.parse_args()
    setup(a.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = People(d,c,a.device)
    if a.names==["check"]:
        for option in (False,True):
            verify(ds,c,a.device,a.source,option)
    else:
        tag = "A1u" if a.blocked else "A1"
        for name in a.names:
            assert name in [arm+i for arm in "CG" for i in "123"]
            fit(name,c,ds,a.device,a.source,STEPS,tag,partial(initial,blocked=a.blocked),
                speed,RATE,loss,BLOCK,addition=addition)
