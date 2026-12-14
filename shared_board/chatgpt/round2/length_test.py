"""HV. Recount ordinary HC trials. Measure attention and length without changing writes."""
from pathlib import Path
import argparse
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
import numpy as np
from lessons import HERE,WORK,load_json,save_json,words
from separate_test import N,B,inventory,reject,key,load,Spoken,Linked,setup,digest,clock
from meaning_test import run


def positions(batch,c):
    rows,_,_,_,swaps = batch
    places = []
    for i in range(B):
        cues = []
        for j in swaps[i%N]:
            a,b = [words(rows[k][j]) for k in (i,(i+N)%B)]
            diff = [u for u,(x,y) in enumerate(zip(a,b)) if x!=y]
            assert len(a)==len(b) and len(diff)==1
            literals = [u for u,w in enumerate(a) if len(w)==8 and w[0].isupper() and w.lower() not in c.inp]
            assert len(literals)==2 and diff[0] in literals
            src = next(u for u in literals if u!=diff[0])
            cues.append([j,src,diff[0]])
        u,v = [words(rows[i][j]) for j in swaps[i%N]]
        assert u[cues[0][1]]==v[cues[1][1]] and u[cues[0][2]]!=v[cues[1][2]]
        places.append(cues)
    return np.asarray(places)


def norm(x):
    return x.double().norm(dim=-1)


def summary(x):
    a = x.double().flatten().cpu().numpy()
    assert np.isfinite(a).all()
    return dict(n=len(a),low=float(a.min()),mean=float(a.mean()),median=float(np.median(a)),
                high=float(a.max()),zeros=int((a==0.).sum()),strong=int((a>.80).sum()))


def compare(x):
    a,b = x.unbind(1)
    length = norm(x)
    denominator = length.prod(-1)
    dot = (a*b).sum(1)
    cosine = (a.double()*b.double()).sum(1)/denominator.clamp_min(1.e-30)
    return dict(norm=summary(length),dot=summary(dot),cos=summary(cosine),
                gap=summary((cosine-dot).abs()),zero=int((denominator==0.).sum()))


def measures(a,b,weight):
    # Include both appearances in both orders. Keep paired denominators.
    kk,kv,vk,vv = weight.flatten(2).unbind(-1)
    out = dict(original=compare(a),projected=compare(reject(a,b)),value=compare(b))
    out.update(source=dict(left=summary(kk),right=summary(kv),rest=summary(1.-kk-kv)),
               meaning=dict(left=summary(vk),right=summary(vv),rest=summary(1.-vk-vv)),
               correct=int(((kk>.8)&(vv>.8)).sum()),swapped=int(((kv>.8)&(vk>.8)).sum()),
               n=kk.numel(),inner=summary((a*b).sum(-1)))
    return out


def analyse(agent,c,batch):
    net = agent.net.relations
    captured,logits = [],[]
    base = net.receive
    def observe(x,q,pos,hidden,params):
        result = base(x,q,pos,hidden,params)
        assert len(logits)==1
        captured.append((q,logits.pop(),*result[:2]))
        return result
    hook = net.attention.register_forward_hook(lambda module,inp,out:logits.append(out))
    try:
        with patch.object(net,"receive",observe):
            original,_ = run(agent,"T",batch,"normal")
    finally:
        hook.remove()
    cols = len(batch[0][0])-2
    assert len(captured)==cols+6 and not logits
    # All reconstruction and token pairing below occur AFTER inference.
    signals = []
    errors = []
    for q,raw,a,b in captured[:cols]:
        rank = torch.arange(q.shape[1],device=q.device,dtype=raw.dtype)
        offset = raw.new_tensor([-.29,.29])[:,None]*rank
        scores = raw[:,:,:2].transpose(1,2)*1.6+offset[None]
        weights = scores.masked_fill(q[...,0].eq(0)[:,None],-1.e4).softmax(-1)
        guess = F.normalize(weights @ net.code(q[...,2:]),dim=-1,eps=.05)
        errors.append((guess-torch.stack((a,b),1)).abs().amax())
        signals.append(weights)
    ij = torch.as_tensor(positions(batch,c),device=agent.device)
    slots = torch.arange(B,device=agent.device)[:,None]
    updates = ij[:,:,0]
    w = torch.stack(signals,1)[slots,updates]
    mix = w.gather(3,ij[:,:,None,1:].expand(-1,-1,2,-1))
    a,b = [torch.stack(v,1)[slots,updates] for v in list(zip(*captured[:cols]))[-2:]]
    assert a.shape==b.shape==(B,2,128) and mix.shape==(B,2,2,2)
    out = measures(a,b,mix)
    out["maximum_error"] = float(torch.stack(errors).max().item())
    out["ordinary"] = {k:original[k] for k in ("full","ack","ack_n","donor","erase","parity")}
    out["panel"] = key(batch)
    return out


@torch.inference_mode()
def evaluate(name,c,panels,device):
    model,meta = load(name,c,device,"H1R")
    agent = Linked(model,c)
    record = dict(name=name,meta=meta,model_hash=digest(model.state_dict()),started=clock())
    for tag,arr in zip(("first","fresh"),panels):
        record[tag] = analyse(agent,c,arr[int(name[1]),"T"])
        print(clock(),name,"HV",tag,"recorded",flush=True)
    assert record["model_hash"]==digest(model.state_dict())
    record["ended"] = clock()
    save_json(WORK/f"HV_{name}_result.json",record)


def synthetic(panels,c):
    for arr in panels:
        for i in (1,2,3):
            loc = positions(arr[i,"T"],c)
            assert loc.shape==(B,2,3)
            assert (loc[:N]==loc[N:]).all()
    x,y = torch.eye(2)
    a = x.expand(6,2,-1)
    b = y.expand_as(a)
    c = measures(a,b,torch.eye(2).expand(6,2,2,2))
    assert c["n"]==c["correct"]==12 and c["swapped"]==0
    assert c["projected"]["cos"]["median"]==1. and c["original"]["gap"]["high"]==0.
    z = compare(a*.5)
    assert z["gap"]["high"]==.75 and z["zero"]==0
    z = compare(reject(a,a))
    assert z["zero"]==6 and z["cos"]["high"]==0.
    print("Position labels and separate cases of unit, short, zero and orthogonal signals checked.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    pairs = inventory(d,c)
    if a.names==["check"]:
        synthetic(pairs,c)
    else:
        for name in a.names:
            evaluate(name,c,pairs,a.device)
