"""HP. Reconstruct the built-in plastic fit offline. No use in ordinary inference."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import sys
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from alias_model import Linked,load
from chain_probe import stories,CONFIG,N
from alias_test import speak,score,MOTION
from associations import WIDTH,advance,Links
from scenes import COLOURS,mask
from lessons import WORK,load_json,save_json,words
from train import setup,clock
from project import Spoken

SALT = 628771
REG = .025


def locate(texts,items,truth):
    """For summary only. Identify true path edges and final statements."""
    trails,terminals = [],[]
    for lines,names,chain in zip(texts,items,truth):
        rows = [set(words(line)) for line in lines[:-2]]
        linked = [names[i] for i in chain]
        def index(*w):
            value = [i for i,x in enumerate(rows) if set(w)<=x]
            assert len(value)==1
            return value[0]
        trail = [index(a,b) for a,b in zip(linked,linked[1:])]
        terminal = [index(linked[-1])]+[index(c) for c in COLOURS if c!=linked[-1]]
        assert trail[-1]==terminal[0] and len(set(trail))==len(trail) and len(set(terminal))==3
        trails.append(trail)
        terminals.append(terminal)
    return np.array(trails),np.array(terminals)


def independent(k,g,z):
    # Projection along each write separately. No information from any
    # other key affects that coefficient. Match product size afterwards.
    return (z[:,None] @ k.mT).squeeze(1)*g.squeeze(2)/(REG+g.squeeze(2)*k.square().sum(2))


def reconstruct(k,v,g,z):
    """Recompute together via a smaller Gram system over the history.
    Used only for verification. Double precision, independent of online
    recurrence. P=(I+X'X)^-1. M=P X'Y. Diagonal strength g / ridge.
    """
    w = (g/REG).sqrt()
    x = k*w
    eye = lambda n:torch.eye(n,dtype=k.dtype,device=k.device)
    solve = torch.linalg.solve(eye(x.shape[1])+x @ x.mT,x)
    p = eye(x.shape[2])-x.mT @ solve
    m = solve.mT @ (w*v)
    coeff = ((z[:,None]@solve.mT).squeeze(1))*w.squeeze(2)
    return p,m,coeff,independent(k,g,z)


def observe(writes,z,memory,product,ids):
    # Small chunks to cap memory, with no solver in the forward pass.
    errors = []
    coupled,separate = [],[]
    data = [torch.stack(parts,1) for parts in zip(*writes)]
    for values in zip(*(x.split(32) for x in (*data,z,*memory,product))):
        k,v,g,a,p,m,current = [t.double() for t in values]
        u,b,co,ind = reconstruct(k,v,g,a)
        estimated = (co[:,None]@v).squeeze(1)
        errors.append(torch.stack([(i-j).abs().amax() for i,j in ((p,u),(m,b),(current,estimated))]))
        coupled.append(co)
        separate.append(ind)
    err = torch.stack(errors).amax(0).tolist()
    assert max(err)<=.001,err
    trail,last = ids
    def attribution(xs):
        weight = torch.cat(xs).abs().cpu().numpy()
        on_path = np.take_along_axis(weight,trail,axis=1)
        ending = np.take_along_axis(weight,last,axis=1)
        winner = ending[:,0]>ending[:,1:].max(1)
        return dict(wins=int(winner.sum()),distribution=np.quantile(on_path,[.1,.5,.9],axis=0).tolist(),
                    median_other=float(np.median(ending[:,1:])),
                    example=[weight[i,trail[i]].tolist() for i in (0,N)])
    return dict(error=err,coupled=attribution(coupled),individual=attribution(separate))


def monitor_receive(layer,writes):
    old = layer.receive
    def record(self,*args,**kw):
        key,value,gain,control = old(*args,**kw)
        writes.append((key,value,gain))
        return key,value,gain,control
    return MethodType(record,layer)


def single(mode,writes,records):
    def run(self,z,memory,params,ticks):
        assert ticks==1
        p,m = memory
        candidate = (z[:,None]@m).squeeze(1)
        if mode=="one":
            records.append((writes[:-1],z,memory,candidate))
        if mode=="exchange":
            candidate = candidate.roll(N,0)
        elif mode=="separate":
            # These are actual writes of this replay only. The newest
            # write belongs to the request and is not yet available.
            k,v,g = (torch.stack(parts,1) for parts in zip(*writes[:-1]))
            alpha = independent(k,g,z)
            alone = (alpha[:,None]@v).squeeze(1)
            candidate = F.normalize(alone,dim=1,eps=1.e-12)*candidate.norm(dim=1,keepdim=True)
        else:
            assert mode=="one"
        scale = math.sqrt(WIDTH)
        occupied = 1.-((z[:,None]@p).squeeze(1)*z).sum(1,keepdim=True)
        size = candidate.norm(dim=1,keepdim=True)
        gate = torch.cat(((z*scale).tanh(),(candidate*scale).tanh(),
                          (2*occupied-1).expand(-1,12).tanh(),(2*size-1).expand(-1,12).tanh()),1)
        pulses,_ = self.internal(gate[:,None],None,params[2])
        slope = self.slope.clamp(0.,3.3).exp()
        openness = (slope*(occupied-self.offset)+self.aperture(pulses[:,0])).sigmoid()
        z = F.normalize(torch.lerp(z,candidate,openness),dim=-1,eps=.05)
        return (z*scale).tanh(),pulses[:,0]
    return run

def measure(agent,name,d,c,key):
    rows,truth,items,want,view = stories(d,c,int(name[1]),key,SALT)
    hashes = hashlib.blake2b(digest_size=16)
    hashes.update(json.dumps(rows,sort_keys=True).encode())
    for x in (*view,want):
        hashes.update(x.tobytes())
    ids = locate(rows,items,truth)
    net,layer = agent.net,agent.net.relations
    n = len(rows)
    st = net.start(n)
    pos = torch.as_tensor(view.start,device=agent.device)
    screen = view.raster(mask(want,np.full(n,3)),agent.device)
    parts = list(map(list,zip(*rows)))
    writes = []
    assert "receive" not in vars(layer) and "settle" not in vars(layer)
    layer.receive = monitor_receive(layer,writes)
    try:
        for messages in parts[:-2]:
            st,pos,*_ = speak(agent,messages,st,pos)
    finally:
        del layer.receive
    length = len(writes)
    assert length==3*CONFIG[key][0]
    def requests():
        q,hand,say,end,first = speak(agent,parts[-2],st,pos)
        final,hand,ack,done,last = speak(agent,parts[-1],q,hand,screen,MOTION)
        return say,end,ack,done,first,last,q,final
    keep = net.budget
    full = requests()
    z = dict(inputs=hashes.hexdigest(),n=n,depth=CONFIG[key][0])
    example = [dict(path=[items[i][j] for j in truth[i]],lines=rows[i],centres=view.xy[i].tolist(),
                    outcomes={}) for i in (0,N)]
    def record(measured,mode):
        y,end,ack,done,first,last,_,_ = measured
        view_path = last.cpu().numpy()
        def against(target):
            return score(y,end,view_path[:,:,:2],view_path[:,:,2]>0,view_path[:,:,3]>0,view,target,None)
        result = against(want)
        if mode=="exchange":
            result["donor"] = against(np.roll(want,N))
        result["ack"] = int(((ack=="Okay.")&done).sum())
        result["during_question"] = int(first[:,:,2:].bool().any(2).any(1).sum())
        z[mode] = result
        for i,ex in zip((0,N),example):
            ex["outcomes"][mode] = dict(answer=y[i],ack=ack[i],end=bool(end[i]),
                                        final=view_path[i,-10:,:2].astype(float).round(4).tolist())
    record(full,"normal")
    net.budget = 1
    try:
        ref = requests()
        layer.receive = monitor_receive(layer,writes)
        for mode in ("one","separate","exchange"):
            del writes[length:]
            observed = []
            layer.settle = MethodType(single(mode,writes,observed),layer)
            sample = requests()
            assert len(writes)==length+2
            if mode=="one":
                assert len(observed)==2
                assert all(np.array_equal(x,y) for x,y in zip(ref[:4],sample[:4]))
                assert all(torch.equal(x,y) for x,y in zip(ref[4:6],sample[4:6]))
                for a,b in zip(ref[6:],sample[6:]):
                    assert all(torch.equal(x,y) for x,y in zip(a,b))
                z["parity"] = True
                for lab,rec in zip(("question","action"),observed):
                    z[lab] = observe(*rec,ids)
            record(sample,mode)
    finally:
        net.budget = keep
        if "settle" in vars(layer):
            del layer.settle
        if "receive" in vars(layer):
            del layer.receive
    return z,example


@torch.inference_mode()
def run(name,d,c,device):
    net,meta = load(name,c,device,"H1R")
    system = Linked(net,c)
    z,ex = dict(started=clock(),salt=SALT,name=name,meta=meta),{}
    for key in CONFIG:
        z[key],ex[key] = measure(system,name,d,c,key)
        print(clock(),name,"HP",key,flush=True)
    z["ended"] = clock()
    save_json(WORK/f"HP_{name}_examples.json",ex,compact=True)
    save_json(WORK/f"HP_{name}_result.json",z)


def checks(d,c,device):
    torch.manual_seed(37942)
    for key in CONFIG:
        for seed in (1,2,3):
            text,ids,items,goal,view = stories(d,c,seed,key,SALT)
            route,last = locate(text,items,ids)
            assert route.shape==(2*N,CONFIG[key][0])
            assert np.array_equal(route[:,-1],last[:,0])
    for n in (3,18,28):
        create = lambda *shape:torch.randn(*shape,device=device,dtype=torch.float64)
        k = F.normalize(create(17,n,WIDTH),dim=2)
        v = F.normalize(create(17,n,WIDTH),dim=2)
        k[:,1] = k[:,0]
        g = create(17,n,1).sigmoid()
        z = F.normalize(create(17,WIDTH),dim=1)
        empty = Links(torch.eye(WIDTH,device=device,dtype=k.dtype).expand(17,-1,-1),
                      k.new_zeros(17,WIDTH,WIDTH))
        live = empty
        summed = torch.zeros_like(live.coupling)
        for a,b,w in zip(*(x.unbind(1) for x in (k,v,g))):
            live = advance(a,b,w,live)
            summed += advance(a,b,w,empty).coupling
        p,m,alpha,alone = reconstruct(k,v,g,z)
        for x,y in ((p,live.metric),(m,live.coupling),(alpha[:,None]@v,z[:,None]@m),
                    (alone[:,None]@v,z[:,None]@summed)):
            torch.testing.assert_close(x,y,atol=1.e-9,rtol=1.e-9)
    print("All path indices, exact coupled and independent solves checked.")
    from associations import Association
    from write_report import grade
    for arm in "CG":
        dummy = Association(arm,12,8,1,(16,16,16,16)).to(device)
        initial = Links(live.metric.float(),live.coupling.float())
        newest = list(zip(*(a.float().unbind(1) for a in (k,v,g))))
        history = newest+[None]
        phys = dummy.physical()
        start = z.float()
        ref = dummy.settle(start,initial,phys,1)
        for mode in ("one","exchange","separate"):
            log = []
            branch = single(mode,history,log)(dummy,start,initial,phys,1)
            assert all(x.isfinite().all() for x in branch)
            if mode=="one":
                assert all(torch.equal(u,b) for u,b in zip(branch,ref))
                # The attribution examples normally use indices 0 and N.
                # Exercise the exact solve above separately on this smaller batch.
                _,a,b,product = log[0]
                assert torch.equal((a[:,None]@b.coupling).squeeze(1),product)
            else:
                assert not torch.equal(branch[0],ref[0])
    a = dict(n=384,sentence=320,both=307,pairs=112)
    coef = dict(coupled=dict(wins=349),individual=dict(wins=126))
    probe = dict(one=a,separate=dict(a,both=10),exchange=dict(a,both=9,donor=a),
                 question=coef,action=coef)
    assert all(grade(dict(S=probe,N=probe)).values())
    lost = dict(probe,one=dict(a,both=192))
    assert not grade(dict(S=probe,N=lost))["N"]
    print("Both cells, equality, synthetic controls and grade boundaries checked.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    setup(args.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    data = load_json(WORK/"practice.json")
    codec = Spoken(data)
    if args.names==["check"]:
        checks(data,codec,args.device)
    else:
        for name in args.names:
            run(name,data,codec,args.device)
