"""V2. A new write rule in the same listener. Train from ordinary answers."""
from functools import partial
from pathlib import Path
import argparse
import hashlib
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Q,WORK,words,load_json
from project import Spoken
from train import setup
from assemble import digest
from alias_model import Linked
from social_fit import fit,check,practice,joint
from varied_fit import loss as previous,scale
from several_lesson import Mentions
from several_words import ACK,ROLES,held,target
from several_model import initial

STEPS = 9300
BLOCK = ("several","chat","several","several","mix","several","links","several","chat","several")
RATE = .00123


def speed(k):
    if k.startswith("currents.cells."):
        return 5.5 if k.endswith((".pair",".logit_g",".rest")) else 1.75
    if k.startswith("currents."):
        return 1.90
    if k.startswith(("focus.","plastic.")):
        return .89
    return .65*scale(k)


def addition(net,old,meta):
    assert digest({k:v for k,v in net.state_dict().items() if not k.startswith("currents.")})==old["model_hash"]
    delta = sum(p.numel() for p in net.currents.parameters())
    assert meta["total"]==old["total"]+delta
    meta.update(added=delta,blocked=net.blocked,model_parent=old["model_hash"])


def objective(net,mode,data):
    if mode!="several":
        return previous(net,mode,data)
    fixed = net.physical()
    turn = joint(net,data[:,:,:Q],fixed)[0]
    gold = data[:,:,Q:].flatten(0,1)
    lp = net.logprob(turn,gold,fixed)
    terms = -(lp*gold[...,0].ne(0)).sum(1)
    # Every complete utterance and reply, no special supervision of names.
    weight = 1.+1.25*terms.detach()/(1.+terms.detach())
    return (terms*weight).mean()


def examples(c,data,inventory):
    read = lambda row:[c.pool[x] for x in row if x>1]
    for episode in data:
        memory = {}
        asked = set()
        for row in episode:
            q,a = read(row[:Q]),read(row[Q:])
            role = [ROLES.index(x) for x in [w.lower().removesuffix("'s") for w in q] if x in ROLES]
            names = [w for w in q if w in inventory]
            if a==words(ACK):
                assert not asked and 1<=len(names)==len(role)<=3
                assert all(not held(w) for w in names)
                memory.update(zip(role,names,strict=True))
            else:
                i, = role
                assert not names and i not in asked
                assert a==words(target(i,memory[i]))
                asked.add(i)
        assert 2<=len(asked)<=3 and asked==set(memory)


def verify(ds,c,device,source):
    inventory = {c.pool[x] for x in ds.names}
    assert all(len(w)==10 and w.istitle() and w.lower() not in c.inp for w in inventory)
    for seed in (1,2,3):
        for j in (0,70,1478,3063,5929,7811,9299):
            examples(c,ds.make(j,seed),inventory)
            a,b = hashlib.blake2b(),hashlib.blake2b()
            for out in (a,b):
                ds.sample("several",j,seed,out)
            assert a.digest()==b.digest()
    for option in (False,True):
        loader = partial(initial,blocked=option)
        check(ds.old,c,device,source,loader,Linked,previous)
        for arm in "CG":
            net,old = practice(arm+"1",c,device,source,loader)
            meta = dict(total=sum(v.numel() for v in net.parameters()))
            addition(net,old,meta)
            pack = ds.sample("several",7824,1,hashlib.blake2b())
            loss = objective(net,"several",pack)
            assert loss.isfinite()
            loss.backward()
            for k,v in net.currents.named_parameters():
                assert v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().max()>0,k
            with torch.inference_mode():
                session = Linked(net.eval(),c)
                data = pack[:8,:,:Q]
                sequence = joint(net,data,session.fixed,hard=True)[0]
                state = net.start(len(data))
                for j in range(data.shape[1]):
                    t,_ = net.listen_once(data[:,j:j+1],state,None,session.fixed,session.command_fixed,
                                          session.ink_fixed,None,None,session.params)
                    ids = slice(j,None,data.shape[1])
                    for a,b in ((t.context,sequence.context[ids]),(t.spelling,sequence.spelling[ids]),
                                (t.key,sequence.key[:,:,j:j+1]),(t.write,sequence.write[:,:,j:j+1])):
                        torch.testing.assert_close(a,b,atol=.0018,rtol=.001)
                    state = t.state
                torch.testing.assert_close(state.matrix,sequence.state.matrix,atol=.0018,rtol=.001)
            print(arm,option,meta["total"],meta["added"],"lesson gradients and ordinary online rule checked")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--source",default="Q1R")
    ap.add_argument("--blocked",action="store_true")
    a = ap.parse_args()
    setup(a.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = Mentions(d,c,a.device)
    if a.names==["check"]:
        verify(ds,c,a.device,a.source)
    else:
        tag = "V2u" if a.blocked else "V2"
        for name in a.names:
            assert name in [arm+i for arm in "CG" for i in "123"]
            fit(name,c,ds,a.device,a.source,STEPS,tag,partial(initial,blocked=a.blocked),
                speed,RATE,objective,BLOCK,addition=addition)
