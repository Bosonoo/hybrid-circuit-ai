"""SOURCEVIEWR. Generate fresh practice with the original frozen linked writer.

The post feature and the state after the question are logged BEFORE
decoding. The examiner compares the full response to the drafted name
after generation. No correction writes into the state or observation.
"""
from pathlib import Path
from time import monotonic
import os
import sys
os.environ.setdefault("RAYON_NUM_THREADS","1")
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sourceview_fit import w,data,ref,c,tokenizer,fit
from incharacter_cases import name,short
from seafold_read import Clock,freeze
import sourceviewr_cases as examples


def directory(h,i):
    assert i in (1,2,3)
    return h/f"v2sourceviewr{i}"


def scripts():
    return {x:w.digest(Path(__file__).with_name(x+".py"))for x in (
          "sourceviewr_collect","sourceviewr_cases","sourceview_cell","sourceview_cases",
          "incharacter_cases","incharacter_lesson","foreshadow_cases","seafold_read",
          "rattan_exam","rattan_train","sourceview_fit")}


def inputs(tok,lines,first):
    seq=[]
    for text in lines:
        ids=tok.encode(text).ids
        assert tok.decode(ids)==text and len(ids)
        seq.append(([0]if first else [])+[1,*[8+j for j in ids],3,2])
    return seq


def step(clock,mask,tok,lines,s=None,story=None):
    codes,state=clock.advance(inputs(tok,lines,s is None),s)
    start=freeze(state)
    cols=clock.net.interaction.cols
    log=codes.float()
    subset=log.index_select(1,cols)
    outside=log.index_fill(1,cols,-torch.inf).logsumexp(-1,keepdim=True)
    live=state[:,c.link.SIZE-c.link.LINKS:c.link.SIZE]
    contact=torch.cat((c.meaning(lines),c.link.reduce(state[:,-128:]),live,
                  c.summary(torch.cat((subset,outside),1))),1)
    assert contact.shape==(12,c.D)and torch.isfinite(contact).all()
    assert torch.equal(live,state[:,clock.layout[0][0]-64:clock.layout[0][0]])
    assert freeze(state)==start
    active=torch.ones(12,dtype=torch.bool)
    issued=[]
    bad=0
    for k in range(12 if story is None else 192):
        eligible=codes.masked_fill(~mask,-torch.inf)
        choice=eligible.argmax(-1)
        if story is not None:
            noise=(eligible.double()/.8).softmax(-1).cumsum(-1)
            sample=(noise<=story[k,:,None]).sum(1)
            choice=torch.where(torch.arange(12)%2==0,choice,sample)
        assert mask[choice].all()
        bad+=int((active&~mask[codes.argmax(-1)]).sum())
        issued.append(torch.where(active,choice,-1))
        clock.x[:,0].copy_(choice)
        out=clock.one()
        state=torch.where(active[:,None],out[:,4096:],state)
        clock.buf.copy_(state)
        codes=out[:,:4096].clone()
        clock.ticks+=1
        active=active&choice.ne(3)
        if not active.any():break
    ids=torch.stack(issued,1).tolist()
    text=[tok.decode([x-8 for x in seq if x>=8])for seq in ids]
    return state,text,active,contact,dict(initial=start,sequence=w.stamp(ids),blocked=bad,
             final=freeze(state),ended=int((~active).sum()),pieces=len(ids[0]),contact=freeze(contact))


def group(clock,mask,tok,cards,i,j,reverse):
    chunk=[]
    prior=None
    for slot in zip(*(q[0]for q in cards),strict=True):
        story=slot
        chunk.append(list(slot))
    rows=[]
    for texts in chunk[:-1]:
        prior,_,_,_,proof=step(clock,mask,tok,texts,prior)
        rows.append(proof)
    rng=torch.Generator().manual_seed(examples.SEED+100*i+j)
    rolls=torch.rand(192,12,generator=rng,dtype=torch.float64)
    saved,drafts,truncated,_,mark=step(clock,mask,tok,list(story),prior,rolls)
    heroes=[name(s,q)if not end else ""for s,q,end in zip(drafts,story,truncated,strict=True)]
    later,_,_,_,hello=step(clock,mask,tok,[q[1]for q in cards],saved)
    checks={}
    feature={}
    for n in (range(7,-1,-1)if reverse else range(8)):
        lines=[t[2][n%4]for t in cards]
        old=later if n>=4 else saved
        lock=freeze(old)
        _,sent,open_,signal,receipt=step(clock,mask,tok,lines,old)
        assert lock==freeze(old)
        fail=[int(not target or more or short(reply)!=target)
              for target,more,reply in zip(heroes,open_,sent,strict=True)]
        checks[str(n)]=dict(receipt=receipt,missing=fail)
        feature[n]=torch.cat((signal,torch.tensor(fail)[:,None]),1)
    return torch.cat([feature[n]for n in range(8)]),dict(context=rows,written=mark,
         valid=[int(bool(x))for x in heroes],hello=hello,views=checks,stream=freeze(rolls))


@torch.no_grad()
def collect(h,i,phase):
    data.check(h)
    assert phase in ("collect","verify")
    start=monotonic()
    root=directory(h,i)
    root.mkdir(exist_ok=True)
    net,book,_,seal=ref.source(h,i,"cpu","cpu","linked","full")
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    tok=tokenizer(h)
    visits=list(examples.wording(i))
    assert len(visits)==8
    clock=Clock(net,"cpu")
    assert clock.layout[0]==(c.link.SIZE,)and clock.layout[-1][-1]==128
    proof=dict(files=scripts(),parent=seal,seed=i,visits=w.stamp(visits),calibration=clock.proof,parts={})
    reverse=phase=="verify"
    for j in (range(7,-1,-1)if reverse else range(8)):
        data.free(h)
        x,d=group(clock,mask,tok,visits[j],i,j,reverse)
        assert x.shape==(96,c.D+1)
        path=root/f"lesson{j}.f32"
        if not reverse:fit.save(path,x.contiguous().numpy().astype("<f4").tobytes())
        assert freeze(x)==w.digest(path)
        proof["parts"][str(j)]=dict(file=freeze(x),**d)
        # Preserve small progress receipts and exact hashes on interruption.
        fit.write(root/f"{phase}_{j}.json",dict(proof=proof["parts"][str(j)],seconds=monotonic()-start))
        print("SOURCEVIEWR",i,phase,j,clock.ticks,round(monotonic()-start,2),flush=True)
    assert w.flat(net)==seal["net"]
    proof["ticks"]=clock.ticks
    if reverse:assert proof==w.read(root/"collect.json")["proof"]
    fit.write(root/(phase+".json"),dict(proof=proof,seconds=monotonic()-start))
    print("Verified",i,phase,w.stamp(proof),flush=True)


if __name__=="__main__":collect(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
