"""KEEPER. Two voltage time scales and one learned yes/no contact.

The trained cascade is frozen. A break is the actual user boundary, never
an intervention by a labelled test case. Sparse evaluator branches below
reuse exact candidate states of this same transition.
"""
from collections import defaultdict
from io import BytesIO
import random

import torch

from keeper_cases import CAP, RIDGE, SEED, POLICIES


def take(s,idx):
    return tuple(tuple(v[idx] for v in layer) for layer in s)


def gather(chunks):
    return tuple(tuple(torch.cat(t) for t in zip(*parts,strict=True))
                 for parts in zip(*chunks,strict=True))


def choose(gate,fresh,old):
    # Saturated complementary conductances transmit one branch in full.
    return tuple(tuple(torch.where(gate[:,None],x,y) for x,y in zip(a,b,strict=True))
                 for a,b in zip(fresh,old,strict=True))


def active(state,depth):
    return state[depth-1][0]


def gap(a,b):
    return max((x-y).abs().max().item() for xa,xb in zip(a,b,strict=True)
               for x,y in zip(xa,xb,strict=True))


def clone(state):
    # Only our own in-memory tensors. A fresh deserialiser reads each one.
    buf=BytesIO()
    torch.save(state,buf)
    buf.seek(0)
    candidate=torch.load(buf,weights_only=True,map_location="cpu")
    assert gap(candidate,state)==0
    return candidate


def ridge(x,y):
    # Centring and scaling use only the training histories. Absorb into
    # one final conductance vector and threshold. No feature cache at use.
    feat=x.double()
    target=y.double()
    avg=feat.mean(0)
    dev=feat.std(0,unbiased=False).clamp_min(1.e-4)
    centered=(feat-avg)/dev
    eye=torch.eye(feat.size(1),dtype=torch.float64)
    w=torch.linalg.solve(centered.T@centered+RIDGE*len(x)*eye,centered.T@(target-target.mean(0)))
    w=w/dev[:,None]
    b=target.mean(0)-avg@w
    result=torch.cat([w,b[None]],0).float()
    assert torch.isfinite(result).all()
    return result


def gates(w,v):
    return (v.float()@w[:-1]+w[-1])>0


def grouped(net,sequences,prior=None):
    # Never advance a padded contact. Grouping does not consult targets.
    buckets=defaultdict(list)
    for i,s in enumerate(sequences):
        assert len(s)>0
        buckets[len(s)].append(i)
    batch=[]
    states=[]
    scores=[]
    for width,ids in sorted(buckets.items()):
        size=max(1,min(128,1152//width))
        for start in range(0,len(ids),size):
            idx=ids[start:start+size]
            seq=torch.tensor([sequences[j] for j in idx],dtype=torch.long)
            init=take(prior,idx) if prior is not None else None
            a,s=net(seq,init)
            scores.append(a[:,-1].clone())
            states.append(s)
            batch+=idx
    inv=torch.argsort(torch.tensor(batch))
    return torch.cat(scores)[inv],take(gather(states),inv)


def start(net,count):
    # Same one-time BOS as the ordinary language entry, for every policy.
    return net(torch.zeros((count,1),dtype=torch.long))[1]


def arrival(reader,lines,prior):
    return grouped(reader.net,[[1,*reader.tokens(v),3] for v in lines],prior)[1]


def ask(reader,questions,prior):
    return grouped(reader.net,[[1,*reader.tokens(v),3,2] for v in questions],prior)


def correct_logp(reader,scores,state,target):
    # Used exclusively as teaching feedback on both candidate continuations.
    y=[[*reader.tokens(x),3] for x in target]
    assert all(1<len(q)<=CAP for q in y)
    out=torch.zeros(len(y),dtype=torch.float64)
    for j in range(max(map(len,y))):
        value=torch.tensor([s[j] if j<len(s) else -1 for s in y])
        logged=scores.double().log_softmax(-1)
        out+=torch.where(value>=0,logged.gather(1,value.clamp_min(0)[:,None])[:,0],0.)
        if (value>=8).any():
            scores,state=reader.net(value.clamp_min(0)[:,None],state)
            scores=scores[:,0]
    assert torch.isfinite(out).all()
    return out


def likelihood(reader,rows,states):
    score,state=ask(reader,[r["question"] for r in rows],states)
    return score,state


def lesson(reader,rows):
    # First save the same presented information on both sides. The second
    # example is presented from this stored state in training only.
    blank=start(reader.net,len(rows))
    a=arrival(reader,[r["initial"] for r in rows],blank)
    b=arrival(reader,[r["update"] for r in rows],a)
    first=[r["immediate"] for r in rows]
    later=[r["expected"] for r in rows]
    before=correct_logp(reader,*likelihood(reader,rows,blank),first)
    keep=likelihood(reader,rows,a)
    gain_first=correct_logp(reader,*keep,first)-before
    gain_next=correct_logp(reader,*likelihood(reader,rows,b),later)-correct_logp(reader,*keep,later)
    dv=torch.cat((gain_first,gain_next))
    label=torch.tensor([1.]*len(rows)+[1. if r["change"] else -1. for r in rows])
    x=torch.cat([active(s,reader.net.depth) for s in (a,b)])
    y=torch.stack((label,torch.tanh(dv/2.)),1)
    return x,y,dv


def fit(reader,rows):
    chunks=[lesson(reader,rows[j:j+96]) for j in range(0,len(rows),96)]
    x,y,dv=map(torch.cat,zip(*chunks,strict=True))
    assert len(x)==len(y)==len(dv)==2*len(rows)
    w=ridge(x,y)
    used=gates(w,x)
    truth=y[:,0]>0
    metrics=dict(examples=len(rows),effective_pairs=len(rows)//2,contacts=len(w),
                 targets=len(dv),agreement=int(((dv>0)==truth).sum()),reward_mean=dv.mean().item(),
                 learning_labels=int((used[:,0]==truth).sum()),learning_benefit=int((used[:,1]==truth).sum()))
    return w,metrics,dv


def proposals(reader,mask,scores,state):
    # Autoregressive free responses. Keep the live alphabet mask measurable.
    n=len(scores)
    live=torch.ones(n,dtype=torch.bool)
    records=[dict(ids=[],blocked=0,reason="limit") for _ in range(n)]
    for t in range(CAP):
        real=scores.argmax(-1)
        ids=scores.masked_fill(~mask,-torch.inf).argmax(-1)
        assert mask[ids].all()
        for j in live.nonzero().flatten().tolist():
            record=records[j]
            record["blocked"]+=int(real[j]!=ids[j])
            if ids[j]==3:
                record["reason"]="end"
            else:
                record["ids"].append(ids[j].item())
        live&=ids.ne(3)
        if not live.any() or t+1==CAP:
            break
        logits,state=reader.net(torch.where(live,ids,3)[:,None],state)
        scores=logits[:,0]
    for rec in records:
        rec["text"]=reader.decode(rec["ids"])
    return records


def predict(reader,mask,questions,states):
    return proposals(reader,mask,*ask(reader,questions,states))


def permutation(n,salt):
    row=list(range(n))
    random.Random(SEED+salt).shuffle(row)
    return torch.tensor(row)


def branches(w,depth,first,accepted,missed,correct):
    # No intent flag enters the two learned projections or shuffled gate.
    n=len(correct)
    on=torch.ones(n,dtype=torch.bool)
    a=gates(w,active(first,depth))
    b=gates(w,active(accepted,depth))
    c=gates(w,active(missed,depth))
    actions=dict(continuous=(on,on),first=(on,~on),oracle=(on,correct.bool()))
    for k,title in enumerate(("label","benefit")):
        v=a[:,k]
        u=torch.where(v,b[:,k],c[:,k])
        actions[title]=(v,u)
        # Apply decisions from different matched initial requests and
        # different update events. No member of a pair supplies a label.
        order=permutation(n//2,17)
        vf=v.view(-1,2)[order].flatten()
        candidate=torch.where(vf,b[:,k],c[:,k])
        actions[title+"_permuted"]=(vf,candidate[permutation(n,31)])
    assert set(actions)==set(POLICIES)
    return actions


def deploy(reader,mask,w,series):
    """Uncached implementation for replay checks. No labels or other histories."""
    net=reader.net
    slow=start(net,len(series))
    decisions=[]
    for pos in (0,1):
        fast=arrival(reader,[row[pos] for row in series],slow)
        permit=gates(w,active(fast,net.depth))[:,0]
        slow=choose(permit,fast,slow)
        decisions.append(permit)
    return decisions,predict(reader,mask,[row[2] for row in series],slow)


def examine(reader,mask,w,rows):
    net=reader.net
    initial=start(net,len(rows))
    first=arrival(reader,[r["initial"] for r in rows],initial)
    shared=clone(first)
    updates=[r["update"] for r in rows]
    accepted=arrival(reader,updates,shared)
    missed=arrival(reader,updates,initial)
    assert gap(first,shared)==0
    choices=branches(w,net.depth,first,accepted,missed,torch.tensor([r["change"] for r in rows]))
    questions=[r["question"] for r in rows]
    # Element 0 means no writes. Element 1 means keep only the second.
    # Element 2 means keep only the first. Element 3 means keep both.
    replies=[predict(reader,mask,questions,s) for s in (initial,missed,first,accepted)]
    paths={}
    for key,(a,b) in choices.items():
        route=(2*a.long()+b.long()).tolist()
        paths[key]=[dict(first=int(a[i]),second=int(b[i]),output=replies[step][i])
                    for i,step in enumerate(route)]
    for j,name in enumerate(("label","benefit")):
        flags,out=deploy(reader,mask,w[:,j:j+1],[(r["initial"],r["update"],r["question"]) for r in rows])
        assert all(torch.equal(f,g) for f,g in zip(flags,choices[name],strict=True))
        assert [s["output"] for s in paths[name]]==out
    return paths
