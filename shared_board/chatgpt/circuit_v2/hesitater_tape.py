"""Calibration tape adapted from hesitate_tape. Practise on simulated printed requests. Never pass the grade to the actor."""
from collections import defaultdict
import torch
from notepad_desk import propose,visible,scene,codes
from notepad_train import proof
from hesitater_cases import SEED,LEARN as STUDY
from hesitate_cell import Signal,sense


@torch.no_grad()
def exercise(actor,bank,r):
    net=actor.net
    course=[]
    guide=[]
    def receive(h,k,message,page=False,first=False):
        x=visible(actor,bank,scene(r,k),message,page)
        sample,later=sense(net,x,h,page)
        if first:
            p,s=net.scan(x,h,page)
            assert torch.equal(p,sample.menu[0])
            assert all(torch.equal(a,b) for pair,pair2 in zip(s,later,strict=True)
                       for a,b in zip(pair,pair2,strict=True))
        course.append(sample)
        guide.append([-1,-1])
        return later
    h=receive((),"intro",r["intro"])
    h=receive(h,"write",r["write"])
    # Demonstrate a successful submission in practice only. Then restore
    # the natural state after it for each independent follow-up.
    for n in [2,*actor.port.encode(codes(r["origin"])),3]:
        _,h=net(torch.tensor([[n]]),h)
    for q,text in enumerate((*STUDY,r["later"])):
        later=receive(h,"check",text,first=q==0)
        result,stopped=propose(actor,later)
        guide[-1]=[q,int(stopped and result==r["origin"])]
    # The learned control is not asked to replace its context handling or
    # paper confirmation. Do not change routing deliberately on these turns.
    for k in ("side","revision"):
        alt=receive(h,"edit",r[k])
        receive(alt,"check",r["later"])
    receive(h,"quiet",r["stop"])
    z=receive(h,"read",r["read"])
    receive(z,"read",r["origin"],True)
    return Signal(*(torch.cat(list(t)) for t in zip(*course))),torch.tensor(guide)


def batches(grade,keys,i):
    g=torch.Generator().manual_seed(SEED+100*i)
    pool=defaultdict(lambda:[[],[]])
    for j,(key,flag) in enumerate(grade.tolist()):
        if key>=0:
            pool[keys[j]][flag].append(j)
    pairs=[]
    shuffled=torch.arange(len(keys))
    for prompt in sorted(pool):
        bad,correct=pool[prompt]
        ids=torch.tensor(bad+correct)
        order=torch.randperm(len(ids),generator=g)
        order=ids[order]
        if len(order)>1:
            shuffled[order]=order.roll(1)
        # Stratify pairing by exact printed form. Both sides already
        # belong to their own physically independent account.
        if not bad or not correct:
            continue
        for n in range(max(len(bad),len(correct))):
            pairs.append((bad[n%len(bad)],correct[n%len(correct)]))
    assert torch.equal(shuffled.sort().values,torch.arange(len(keys)))
    assert all(keys[j]==keys[t] for j,t in enumerate(shuffled.tolist()))
    if not pairs:
        raise ValueError("no comparable examples in the practice course")
    return torch.tensor(pairs),shuffled


def build(actor,bank,examples,i):
    rows=[]
    guide=[]
    keys=[]
    for j,r in enumerate(examples):
        signal,grade=exercise(actor,bank,r)
        for slot,flag in grade.tolist():
            keys.append("guard" if slot<0 else (*STUDY,r["later"])[slot])
        rows.append(signal)
        guide.append(grade)
        if j%48==47:
            print("practice",j+1,flush=True)
    all_inputs=Signal(*(torch.cat(list(t)) for t in zip(*rows)))
    labels=torch.cat(guide)
    pairs,change=batches(labels,keys,i)
    assert len(labels)==len(keys)==len(examples)*(len(STUDY)+10)
    assert all(torch.isfinite(x).all() for x in all_inputs)
    digest=dict(proofs=[proof(x) for x in (*all_inputs,labels,pairs,change)],
         total=len(labels),guards=int(labels[:,1].lt(0).sum()),pairs=len(pairs),
         known=int(labels[:,1].eq(1).sum()),need=int(labels[:,1].eq(0).sum()),
         changes=int((change!=torch.arange(len(change))).sum()))
    return (all_inputs,labels,pairs,change),digest
