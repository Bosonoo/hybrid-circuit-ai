"""Y1R. Only the existing word-rate feedback rule acquires parameters."""
from pathlib import Path
import sys
import argparse

import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,Q
from project import Spoken
from train import setup
from assemble import digest
from spatial_model import load,Spatial
from modulation import expand,EXTRA
from route_fit import Games,Travels,FIXED,group,old,new_inputs,endpoint,motion,fit,factors,check_training

STEPS = 16800
BLOCK = ("route","mix","route","chat","route","links","route","chat","route","route")


class Short(Travels):
    def draw(self,j,seed):
        return super().draw(j,seed,increment=1320,salt=330179)


def materials(d,c,device):
    ds = Games(d,c,device)
    # Both versions use the same menu of words.
    ds.games = Short(c)
    assert len(c.pool)==len(ds.past.table)
    return ds


def base(name,c,device,source):
    net,prior = load(name,c,device,source)
    expand(net,int(name[1]))
    return net,prior


def extra(net,prior,meta):
    prior_only = {k:v for k,v in net.state_dict().items() if not k.startswith("think.product.")}
    meta["model_parent"] = digest(prior_only)
    assert meta["model_parent"]==prior["model_hash"]
    meta["additional"] = meta["total"]-prior["total"]
    assert meta["additional"]==EXTRA[net.arm]


def objective(net,mode,b):
    if mode!="route":
        return old(net,mode,b,group)
    x,rgb,index = new_inputs(b)
    hand,act,velocity = b[2:]
    fixed = net.physical()
    turn,goal,drive,earlier = group(net,x[:,:,:Q],fixed,rgb,index,still=True)
    target = x[:,:,Q:].flatten(0,1)
    nll = -(net.logprob(turn,target,fixed)*target[...,0].ne(0)).sum(1).reshape(len(x),-1)
    stop,speed = motion(net,goal,hand,act,velocity)
    # As in H1R, add a weak-input demonstration to avoid saturating
    # the spectral sensitivity when practising from a wrong answer.
    aim = endpoint(drive,rgb,hand,act)+.65*endpoint(.28*drive,rgb,hand,act)
    # The same cursor stays still on the blank screen until the last
    # user message. Only a loss on the movement output. No targets on
    # links, page, internal gates, actions, location or direction.
    n,t = x.shape[:2]
    quiet = earlier.reshape(n,t,-1)[:,:-1].flatten(0,1)
    pos = hand[:,None,:1].expand(n,t-1,12,2).flatten(0,1)
    blank = net.hand.sense(None,quiet)
    still = F.softplus(net.hand.step(blank,pos)[0]).mean()
    return (nll.mean()+1.8*nll[:,-2].mean()+.4*nll[:,-1].mean()+
            1.1*stop+9.*speed+.94*aim+2.*still)


def scale(key):
    if key.startswith("think.product."):
        return .95
    if key.startswith("command."):
        return 2.4 if key.endswith((".pair",".logit_g",".rest")) else .58
    return .72*factors(key)


def previous(c,device,source):
    for arm in "CG":
        for seed in (1,2,3):
            name = arm+str(seed)
            net,prior = load(name,c,device,source)
            gen = torch.Generator(device=device).manual_seed(seed+49092)
            inp = 384+net.widths[0]
            x = torch.randn(11,18,inp,device=device,generator=gen).tanh()
            v = torch.randn(11,net.widths[1],device=device,generator=gen).tanh()
            if arm=="C":
                v = v/85.
            with torch.no_grad():
                want = net.think(x,v)
                expand(net,seed)
                meta = {"total":sum(p.numel() for p in net.parameters())}
                extra(net,prior,meta)
                p = net.think.product
                saved = p.project.weight.clone()
                p.project.weight.zero_()
                for y,z in zip(net.think(x,v),want):
                    torch.testing.assert_close(y,z,atol=8.e-5,rtol=1.e-4)
                p.project.weight.copy_(saved)
                net.think.off = True
                for y,z in zip(net.think(x,v),want):
                    assert torch.equal(y,z)
                net.think.off = False
                again = Spatial(arm,c,seed).to(device).eval()
                again.load_state_dict(net.state_dict())
                assert digest(net.state_dict())==digest(again.state_dict())
                # Stress the new path with a larger synthetic feedback
                # matrix and check the two implementations of streaming.
                p.project.weight.mul_(100.)
                whole = net.think(x,v)
                first,carry = net.think(x[:,:7],v)
                last,end = net.think(x[:,7:],carry)
                torch.testing.assert_close(torch.cat((first,last),1),whole[0],atol=.001,rtol=.001)
                assert whole[0].abs().max()<=1. and whole[1].abs().max()<=1.
                assert (whole[0]-want[0]).abs().max()>.001
            print(name,"native step, split, saved loads",meta["additional"])


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--source",default="O1R")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = materials(d,c,a.device)
    if a.names==["check"]:
        previous(c,a.device,a.source)
        check_training(ds,c,a.device,a.source,loader=base,test=objective)
    else:
        assert a.source=="O1R"
        for name in a.names:
            assert name in [arm+i for arm in "CG" for i in "123"]
            fit(name,c,ds,a.device,a.source,STEPS,"Y1R",base,scale,.0016,objective,BLOCK,FIXED,extra)
