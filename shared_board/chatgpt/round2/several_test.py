"""V2. Ordinary full turns and a separate audit of the single-message limit."""
from pathlib import Path
import argparse
import sys

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import WORK,load_json,save_json,CODES,words
from train import setup,clock
from project import Spoken
from alias_model import load,Linked
from assemble import digest
from guest_test import event,TICKS
from several_cases import build,SALT,N,PANELS,WITNESS
from several_words import ACK

BATCH = 48


def local(agent,fn):
    # Capture the input contribution on a diagnostic arm only.
    data = []
    def view(_,inputs,out):
        k,g = out
        data.append((k.double().squeeze(2),g.double().squeeze(2)))
    module = getattr(agent.net,"currents",None)
    hook = module.register_forward_hook(view) if module is not None else None
    try:
        r = fn()
    finally:
        if hook:
            hook.remove()
    if hook:
        assert len(data)==1
    return r,(data[0] if data else None)


def write_step(turn,layers,code,marker):
    # Reconstruct exactly the mathematical update restricted to the three
    # capitals. The first message proposed ONE distribution in each bank.
    tokens = code[:,0,:,2].long()
    at = tokens[:,:,None]==marker[:,None]
    assert (at.sum(1)==1).all() and not (tokens==CODES[WITNESS]).any()
    v = turn.select.double() @ at.double()
    assert v.min()>=0
    key,rate = turn.key[:,:,0].double(),turn.write[:,:,0].double()
    a = torch.zeros_like(key)
    if layers is not None:
        k,b = layers
        a = (k*b).sum(2)
    a += key*rate*(1.-(key*a).sum(-1,keepdim=True))
    pred = a.unsqueeze(-1)*v.unsqueeze(2)
    stored = turn.state.matrix.double().gather(
        3,marker[:,None,None].expand(-1,2,key.shape[-1],-1))
    return a,v,float((pred-stored).abs().max())


def examine(proof,q,branch,layers,words_,marker):
    a,v,diff = proof
    key,rate = branch.key[:,:,0].double(),branch.write[:,:,0].double()
    first = q[:,0,:,2].long()
    assert not (first[:,:,None]==marker[:,None]).any()
    assert not (first==CODES[WITNESS]).any()
    if layers is not None:
        k,b = layers
        a = a-(b*k*(a[:,:,None]*k).sum(-1,keepdim=True)).sum(2)
    scale = (1.-rate)*(a*key).sum(-1,keepdim=True)
    pred = scale*v
    scores = branch.spelling[:,:,0].double()
    actual = scores.gather(2,marker[:,None].expand(-1,2,-1))
    top = scores.argmax(-1)
    # Lowest code wins ties, independent of order of mention.
    first_max = torch.where(v==v.max(-1,keepdim=True).values,
                            marker[:,None],scores.shape[-1]).min(-1).values
    isname = (top[...,None]==marker[:,None]).any(-1)
    bad = isname & ((scale.squeeze(-1)<=0)|(first_max!=top))
    for a,b in zip(top.tolist(),words_,strict=True):
        for idx,spelling in zip(a,b["offers"],strict=True):
            assert not spelling or idx==CODES[spelling[0]]
    return dict(matrix=diff,spelling=float((actual-pred).abs().max()),
                witness=float(scores[:,:,CODES[WITNESS]].abs().max()),
                violation=int(bad.sum()),covered=int(isname.sum()))


def intervene(agent,batch,code):
    # Only the extra word-specific value branch is changed. No change to
    # prompt, command, pooled letters, semantic wires or inherited attention.
    rotated = code[...,2:].clone()
    for row,x in enumerate(batch):
        text = words(x["history"][0])
        ix = [text.index(v) for v in x["old"]]
        rotated[row,0,ix] = code[row,0,ix[1:]+ix[:1],2:]
    def replace(_,args):
        original, = args
        assert torch.equal(original,code[...,2:])
        return (rotated.to(original.dtype),)
    return agent.net.literal.register_forward_pre_hook(replace)


def ask(agent,batch,kind,bound=False,exchange=False,match=None):
    state = agent.net.start(len(batch))
    hand = state.voltage.new_full((len(batch),2),63.5)
    assert not state.matrix.any() and not agent.net.slow.any()
    traces,answers,values,checks = [],[],[],[]
    for q in zip(*(x["history"] for x in batch)):
        prompts = list(q)
        token = agent.tensor(prompts)
        handle = intervene(agent,batch,token) if exchange else None
        try:
            (turn,state,hand,observed),signals = local(agent,lambda:event(agent,prompts,state,hand))
        finally:
            if handle:
                handle.remove()
        traces.append(observed)
        values.append((state,hand))
    if bound:
        assert len(traces)==1 and kind=="D"
        marker = torch.tensor([[CODES[x[0]] for x in r["old"]] for r in batch],device=hand.device)
        proof = write_step(turn,signals,token,marker)
    count = len(batch[0]["role"])
    answers = [[None]*count for _ in batch]
    for i in range(count):
        which = [x["order"][i] if kind=="S" else i for x in batch]
        prompts = [x["queries"][j] for x,j in zip(batch,which)]
        (branch,new,at,spoken),signals = local(agent,lambda:event(agent,prompts,state,hand))
        if bound:
            checks.append(examine(proof,agent.tensor(prompts),branch,signals,spoken,marker))
        if kind=="S":
            state,hand = new,at
        for row,j,said in zip(answers,which,spoken):
            row[j] = said
        values.append((new,at))
    histories = list(map(list,zip(*traces)))
    equal = None
    if match:
        old_h,old_a,old_v = match
        equal = old_h==histories and old_a==answers and all(
            torch.equal(u,v) and all(torch.equal(i,j) for i,j in zip(s,t,strict=True))
            for (s,u),(t,v) in zip(old_v,values,strict=True))
    return histories,answers,values,checks,equal


def collect(agent,cases,kind,bound=False,exchange=False):
    row = dict(records=[],history=[],checks=[],other=[],matches=[])
    assert len(cases)==N and N%BATCH==0
    for i in range(0,N,BATCH):
        batch = cases[i:i+BATCH]
        h,a,v,c,_ = ask(agent,batch,kind,bound)
        row["history"].extend(h)
        row["records"].extend(a)
        row["checks"].extend(c)
        if exchange:
            r,s,_,_,same = ask(agent,batch,kind,False,True,(h,a,v))
            row["other"].extend(s)
            row["matches"].append(same)
    return row


@torch.inference_mode()
def evaluate(name,c,device,prefix):
    earlier = prefix=="V2b"
    loader = load
    if not earlier:
        from several_model import restore
        loader = restore
    net,meta = loader(name,c,device,"Q1R" if earlier else prefix)
    assert meta["name"]==name and meta["model_hash"]==digest(net.state_dict())
    assert not net.training and net.edit.continuous
    agent = Linked(net,c)
    saved = dict(name=name,prefix=prefix,salt=SALT,ticks=TICKS,meta=meta,started=clock())
    for kind in PANELS:
        cases,h = build(int(name[1]),kind)
        for x in cases:
            assert all(v.lower() not in c.inp and v not in c.out for v in x["old"]+x["current"])
        saved[kind] = collect(agent,cases,kind,kind=="D" and (earlier or prefix.endswith("u")),
                              kind=="D" and not earlier)
        saved[kind]["inputs"] = h
        print(clock(),prefix,name,kind,"recorded",flush=True)
    saved["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_several_result.json",saved,compact=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--prefix",choices=("V2b","V2","V2u"),required=True)
    ap.add_argument("--device",default="cpu")
    args = ap.parse_args()
    setup(args.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    codec = Spoken(load_json(WORK/"practice.json"))
    for label in args.names:
        assert label in [k+s for s in "123" for k in "CG"]
        evaluate(label,codec,args.device,args.prefix)
