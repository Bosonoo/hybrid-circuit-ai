"""Where did a real correction or tentative statement change the electrical bank?"""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
import assembly
import checkpoint as ck
import defer_world as w
import defer_cell as d
from trainer import now
from visit_full import fp


LABELS=(*w.LEARN[:4],
        w.Line("actually",True,"","Actually, "),
        w.Line("perhaps",False,"","Perhaps "),
        w.Line("affirm",True," Keep it.","Actually, "),
        w.Line("withdraw",False," Cancel it.","Actually, "))


def data(groups,form,line):
    vocab={(k,n):names for k,n,names in groups}
    examples=[]
    want=[]
    before=[]
    onset=[]
    roles=[]
    for role,size,names in groups:
        words=w.phrases(line,role,form,names)
        examples.extend("Q: "+x+"\n" for x in words)
        onset.extend(len(x)+3-len(line.suffix)-size-2 for x in words)
        row=w.w.ROLES.index(role)
        bank=torch.stack([w.contact(vocab[k,size][1:]+vocab[k,size][:1]) for k in w.w.ROLES],1)
        goal=bank.clone()
        goal[:,row]=w.contact(names)
        before.append(bank)
        want.append(goal)
        roles.extend([row]*len(names))
    ids=w.encode(examples)
    n=max(map(len,ids))
    pad=n-torch.tensor(list(map(len,ids)))
    valid=torch.arange(n)[None]>=pad[:,None]
    seq=torch.stack([F.pad(item,(n-len(item),0)) for item in ids])
    gold=torch.cat(want)
    ix=torch.tensor(roles)
    target=pad+torch.tensor(onset)
    b=torch.arange(len(ix))
    assert torch.equal(seq[b,target+1],gold[b,ix,0].argmax(-1))
    return seq,valid,torch.cat(before),gold,target,ix


def matches(x,y):
    return (x-y).abs().flatten(1).amax(1)<1.e-4


def trace(core,panel):
    x,valid,previous,wanted,target,index=panel
    k=core.initial(len(x)).lkey
    r=w.ready(previous)
    k[:,d.t.PREVIOUS:r.shape[1]]=r[:,d.t.PREVIOUS:]
    b=torch.arange(len(x))
    raw=torch.zeros((len(x),d.t.ROWS*2))
    decision=torch.zeros(len(x))
    strength=torch.zeros(len(x))
    commits=torch.zeros(len(x))
    opened=torch.zeros(len(x))
    seen=[]
    def activation(mod,args,out):
        seen.append((F.linear(args[0],mod.weight,mod.bias),out))
    def preference(mod,args,out):
        decision.copy_(out[:,0])
    ha=core.onset.register_forward_hook(activation)
    hp=core.preference.register_forward_hook(preference)
    try:
        for j in range(x.shape[1]):
            if j==x.shape[1]-1:
                draft=k[:,d.BASE:d.BASE+d.t.CONTACTS].reshape_as(wanted)
            nxt,_,_=core.contact(k,F.one_hot(x[:,j],d.t.VOCAB).float(),valid[:,j])
            k=torch.cat((k[:,:d.t.PREVIOUS],nxt),1)
            pulse=d.t.partition(k[:,:d.z.CUT])[2]
            peak,values=seen.pop()
            assert not seen
            on=target==j
            raw[on]=peak[on]
            strength[on]=values[b,index][on]
            opened[on]=pulse[b,index*0,index,0][on]
            commits+=pulse[:,0,:,0].sum(1)
    finally:
        hp.remove()
        ha.remove()
    final=d.memory(k)
    changed=(final-previous).abs().flatten(2).amax(2)>1.e-4
    written=changed[b,index]
    proposed=matches(draft,wanted)
    exact=matches(final,wanted)
    kept=matches(final,previous)
    other=(changed.sum(1)>written.long())
    voted=decision>0
    return dict(n=len(x),rank=int((raw.argmax(1)==index).sum()),
              supported=int((strength>=.55).sum()),opened=int((opened>.9999).sum()),
              extra=int((commits>1.001).sum()),draft=int(proposed.sum()),sign=int(voted.sum()),
              refused=int((proposed&~voted).sum()),changed=int(written.sum()),
              exact=int(exact.sum()),other=int(other.sum()),kept=int(kept.sum()),
              score_min=float(decision.min()),score_max=float(decision.max()))


def decks(core,groups=None):
    if groups is None:
        groups=w.w.held()
    for form in (0,1):
        for line in LABELS:
            r=trace(core,data(groups,form,line))
            positive=line.true
            yield dict(label=line.label,form=form,positive=positive,**r,
                    right=r["exact"] if positive else r["kept"])


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    net,details=assembly.load(a.checkpoint,"cpu")
    stage=details["config"]["stage"].removeprefix("rehearse_")
    assert stage=="greet"
    seed=net.core.seed
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    started=time.perf_counter()
    ck.record(out/"settings.json",dict(sha256=fp(a.checkpoint),checkpoint=a.checkpoint,seed=seed,
        stage=stage,sources=ck.source(),device="cpu",updates=0,usd=0,os_input=False,at=now()))
    rows=list(decks(net.core))
    for r in rows:
        print(seed,r["form"],r["label"],*[r[k] for k in ("rank","supported","draft","sign","right","other")],flush=True)
    ck.record(out/"crossing.json",dict(seed=seed,stage=stage,rows=rows,seconds=time.perf_counter()-started))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    run(cli.parse_args())
