"""ROLEDROP. Follow the frozen BRAID field and pulse before free composition."""
from pathlib import Path
from time import monotonic
import os
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import braid_run as stage
from braid_run import (c,w,fit,data,readback,tokenizer,panels,freeze)
from rolelens_run import ROLES,RIVAL,GROUPS,direct


def scripts():
    return {**stage.train.scripts(),**{n:w.digest(Path(__file__).with_name(n+".py"))for n in (
        "braid_run","roledrop_run","rolelens_run","writelink_run","seafold_read",
        "lampdesk_cases","foreshadow_cases","incharacter_cases")}}


def site(h,i):
    return h/f"v2roledrop{i}"


def detail(score,wanted,rival):
    n=len(wanted)
    assert score.shape in ((n,3,131),(n,3,132))and score.isfinite().all()
    def top(z):
        full=z.amax(2,keepdim=True)
        draw=(z-full).abs().le(1.e-8).sum(-1)>1
        return z.argmax(2).masked_fill(draw,-1)
    valid=score.gather(2,wanted[:,:,None])
    return dict(elect=top(score).tolist(),word=top(score[:,:,:131]).tolist(),
        order=((score>valid+1.e-8).sum(-1)+1).tolist(),
        value=score.softmax(2).gather(2,wanted[:,:,None])[:,:,0].tolist(),
        margin=(valid-score.gather(2,rival[:,:,None]))[:,:,0].tolist(),
        none=(score.softmax(2)[:,:,131]if score.shape[2]>131 else
              score.new_zeros((n,3))).tolist(),stamp=freeze(score))


def step(net,old,history,tape,tok):
    messages=[readback(tok,r[1+int(r[0]==0):-2])for r in tape]
    x,q,f=c.post.encode(messages,net.lex)
    p=net.port
    new,view,fresh,g=c.hear(p,old,x,f)
    def inspect(bank):
        numbers=c.channels(p.net,c.propagate(p.net,bank))
        return net.layer.read(numbers)
    evidence,level=inspect(view)
    active=net.layer.next(evidence,history)
    # Compare the live route to the deployed intake method on the same input.
    buf=torch.cat([old.flatten(1),history,history.new_zeros(12,4)],1)
    result,gate=net.intake(buf,messages)
    assert torch.equal(gate,g)and torch.equal(result[:,:c.FIELD],new.flatten(1))
    assert torch.equal(result[:,c.FIELD:c.FIELD+c.RANK],active)
    status=dict(field=freeze(new.flatten(1)),drive=freeze(active),post=w.stamp(tape),
                permission=g.tolist(),prior=freeze(old.flatten(1)),input=freeze(x),fresh=freeze(fresh),
                raw=freeze(view),query=freeze(q),before=freeze(history),deposit=freeze(evidence),
                motion=(active-history).norm(dim=1).tolist(),
                delta=(new-old).flatten(1).norm(dim=1).tolist())
    return new,active,status,dict(view=level,saved=inspect(new)[1],omit=inspect(old)[1])


def one(net,chain,tok,group,d):
    old=net.port.net.initial(12)
    pulse=old.new_zeros((12,c.RANK))
    stamps={}
    scores={}
    labels=("job","hello","story")if group=="return"else ("story",)
    for label,tape in zip(labels,chain,strict=True):
        before=old
        old,pulse,stamps[label],probes=step(net,before,pulse,tape,tok)
        for cond,v in probes.items():scores[label+"_"+cond]=v
    # Labels are used below only to grade, or to construct the explicitly
    # privileged short questions from the state before the story request.
    z=[panels.scene("far"if group=="far"else"common",j+12*int(group=="far"),d)for j in range(12)]
    paired=[(u,u["ask"])for u in z]
    scores["prompt"]=torch.stack([direct(net.port,net.lex,before,paired,q,group=="return")
                                    for q in range(3)],1)
    target=torch.tensor([[net.lex[u[q]]for q in ROLES]for u in z])
    other=torch.tensor([[net.lex[u[q]]for q in RIVAL]for u in z])
    out={k:detail(v,target,other)for k,v in scores.items()}
    return dict(target=target.tolist(),rival=other.tolist(),marks=stamps,results=out)


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","replay")and i in (1,2,3)
    data.check(h)
    t=monotonic()
    rev=phase=="replay"
    def order(x):return list(reversed(x))if rev else x
    tok=tokenizer(h)
    proof=dict(seed=i,files=scripts(),tests={})
    for a in order(c.ARMS):
        data.free(h)
        net,book,extra,config=stage.load(h,i,a)
        deck=stage.cards(tok,book,extra)
        items={}
        for g in order(GROUPS):
            for d in order(range(4)):
                name=g+"_"+str(d)
                items[name]=one(net,deck[name][:-1],tok,g,d)
        assert w.flat(net)==config["net"]
        proof["tests"][a]=dict(author=config,deck=w.stamp(deck),items=items)
        print("ROLEDROP",i,a,phase,w.stamp(items),round(monotonic()-t,1),flush=True)
        del net,book,extra
    parent=site(h,i)
    parent.mkdir(exist_ok=True)
    if rev:assert w.read(parent/"exam.json")["proof"]==proof
    path=parent/(phase+".json")
    if path.exists():assert w.read(path)["proof"]==proof
    else:fit.write(path,dict(proof=proof,seconds=monotonic()-t))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
