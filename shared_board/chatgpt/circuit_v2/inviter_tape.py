"""Matched positive and negative histories and preservation controls for INVITER.
Derived from invite_tape.py with the same practice positions and changed wording."""
import torch
from notepad_desk import visible,scene,codes
from notepad_train import proof
from inviter_cases import deck,exercise,EXAMPLES
from invite_cell import Lights,capture


@torch.no_grad()
def build(actor,atlas,records):
    forms=deck()
    samples=[]
    labels=[]
    swapped=[]
    cases=[]
    assert len(records)==EXAMPLES
    for j,(r,plan) in enumerate(zip(records,exercise(),strict=True)):
        def hear(prior,label,k,message,swap=0,check=False,page=False):
            light=visible(actor,atlas,scene(r,k),message,page)
            x,after=capture(actor.net,light,prior,page)
            if check:
                actual,y=actor.net.scan(light,prior,page)
                assert torch.equal(actual,x.menu[0])
                assert all(torch.equal(a,b) for row,row2 in zip(y,after,strict=True)
                           for a,b in zip(row,row2,strict=True))
            samples.append(x)
            labels.append(label)
            swapped.append(1-label if swap else label)
            cases.append(j)
            return after
        h=hear((),-1,"intro",r["intro"],check=True)
        h=hear(h,-1,"write",r["write"])
        # The ordinary teaching boundary. There is no practice target in
        # the actor's inputs on a scored visit.
        for k in [2,*actor.port.encode(codes(r["origin"])),3]:
            _,h=actor.net(torch.tensor([[k]]),h)
        for ix,(form,swap) in enumerate(plan):
            for q,text in enumerate(forms[form]):
                hear(h,1-q,"check",text,swap,check=ix==0)
        for name in ("side","revision"):
            newer=hear(h,-1,"edit",r[name])
            hear(newer,-1,"check",r["later"])
        hear(h,-1,"quiet",r["stop"])
        old=hear(h,-1,"read",r["read"])
        hear(old,-1,"read",r["origin"],page=True,check=True)
        if j%12==11:
            print("practice",j+1,flush=True)
    data=Lights(*(torch.cat(xs) for xs in zip(*samples)))
    targets=torch.tensor([labels,swapped])
    assert targets.shape==(2,EXAMPLES*41)
    assert int((targets[0]!=targets[1]).sum())==EXAMPLES*16
    assert torch.equal(targets[0].sort().values,targets[1].sort().values)
    assert all(torch.isfinite(x).all() for x in data)
    result=dict(inputs=[proof(q) for q in data],goals=proof(targets),accounts=proof(torch.tensor(cases)),
         examples=len(samples),allow=labels.count(1),hold=labels.count(0),keep=labels.count(-1),
         swapped=int((targets[0]!=targets[1]).sum()))
    return data,targets,result
