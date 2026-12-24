"""SOURCEVIEW. Fit only the temporary gate and reusable view projection.

The training deck contains the writer's own practice dialogues. Read
source and success labels only on this side of the evaluation boundary.
"""
from pathlib import Path
from time import monotonic
import os
import sys
os.environ.setdefault("RAYON_NUM_THREADS","1")
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourceview_cell as c
import sourceview_cases as cases
import writelink_train as train
from writelink_train import prior,data,ref,fit,w,tokenizer

EPOCHS=16
BATCH=32
RATE=.003


def scripts():
    return {**prior.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in (
         "sourceview_fit","sourceview_cell","sourceview_cases","foreshadow_data",
         "foreshadow_cases","incharacter_lesson","incharacter_cases","secondpost_cell",
         "lampdesk_cases","towline_cases","writelink_train")}}


def home(h,i):
    assert i in (1,2,3)
    d=h/f"v2sourceview{i}"
    d.mkdir(exist_ok=True)
    return d


@torch.no_grad()
def activity(h,i):
    live,observations,config=prior.lesson(h,i)
    _,root,_,_=ref.pack.package.paths(h,i)
    cfg=w.read(data.location(h,i,"cpu")/"collect.json")["proof"]["config"]
    x,_,cols=data.course(root,cfg)
    deck=w.read(root/"deck.json")
    p=root/"forecast.i16"
    assert deck["seed"]==i and all(deck["payload"][n]==w.digest(root/n)for n in ("forecast.i16","dialogue.i16"))
    order=torch.from_numpy(np.fromfile(p,dtype="<i2").reshape(1024,16,4,5)[cfg["picks"]]).long()
    book=tokenizer(h)
    start=[]
    for v,keys,row in zip(x,order,observations,strict=True):
        buf,pos,idx,states,_=row
        start_here=buf["sense"][:,-1].bool()
        value=torch.cat([buf["raw"]+live(buf["sense"],buf["live"]),buf["base"]],1)
        locations,kinds=keys.reshape(64,5)[pos][:,[0,4]].unbind(1)
        assert torch.equal(locations,torch.nonzero(v.eq(2))[:,1])
        assert torch.equal(idx[start_here],torch.arange(len(pos))) and value.size(1)==len(cols)+1
        messages=[m for line in v.tolist()for m in train.prompts(book,line)]
        assert len(messages)==len(pos)
        who=((3<=kinds)&(kinds<=5)).long()
        owns=(kinds==6)&(pos%4>0)&(keys[pos//4,0,-1]==2)
        who=who+2*owns.long()
        error=torch.bincount(idx[value.argmax(1)!=buf["y"]],minlength=len(pos)).gt(0)
        feats=torch.cat((c.meaning(messages),states,c.summary(value[start_here])),1)
        start.append((feats,who,error.float()))
    X,Y,Z=map(torch.cat,zip(*start))
    assert len(Y)==3968 and int((Y==2).sum())==256 and X.shape==(3968,c.D)
    seal=dict(data=config,forecast=deck["payload"]["forecast.i16"],script=scripts(),
              seed=i,examples=len(Y),turns=torch.bincount(Y).tolist(),
              errors=torch.bincount(Y[Z.bool()],minlength=3).tolist(),values=[ref.r.freeze(t)for t in (X,Y,Z)],
              columns=ref.r.freeze(cols))
    return (X,Y,Z),seal


def openings(i,held):
    rows=cases.deck(i,held)
    f=torch.from_numpy(np.stack([c.section(t)[1]for t,_,_ in rows]))
    y,z=torch.tensor([p[1:]for p in rows]).unbind(1)
    assert f.shape==(len(rows),c.WORDS,c.FILTER)
    return (f,y,z),w.stamp(rows)


def train_one(i,a,examples):
    features,gold,miss=examples
    net=c.make(i,a)
    before=w.flat(net)
    history=[]
    assert len(gold)%BATCH==0
    selector=a=="inspect"
    opt=torch.optim.Adam(net.parameters(),lr=RATE,foreach=False)
    rng=torch.Generator().manual_seed(c.SALT+25+i)
    weights=None if selector else 1./torch.bincount(gold).float()
    for epoch in range(EPOCHS):
        count=0
        agree=0
        error=0.
        for seq in torch.randperm(len(gold),generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            out=net(features[seq])
            if selector:logits=out
            else:logits,q=out
            loss=F.cross_entropy(logits,gold[seq],weight=weights)
            if not selector:
                loss=loss+F.binary_cross_entropy_with_logits(q,miss[seq])
                agree+=int((q.detach().ge(0)==miss[seq].bool()).sum())
            count+=int((logits.detach().argmax(1)==gold[seq]).sum())
            assert torch.isfinite(loss)
            error+=float(loss.detach())
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if not history:
                assert norm>0
                initial=float(norm)
            opt.step()
            history.append([float(loss.detach()),float(norm)])
        if epoch==EPOCHS-1:last=[error*BATCH/len(gold),count,agree]
    assert before!=w.flat(net)and len(history)==len(gold)*EPOCHS//BATCH
    return net.eval().requires_grad_(False),dict(before=before,after=w.flat(net),params=net.count,
         updates=len(history),initial=initial,last=last,trace=history)


@torch.no_grad()
def resolve(reader,deck):
    f,y,z=deck
    out=reader(f)
    chosen=out.argmax(1)
    assert torch.isfinite(out).all()
    # Flip the order of intact local windows. The embedded position
    # currents travel with each window, so selection must follow.
    altered=reader(f.flip(1)).flip(1)
    assert torch.allclose(out,altered,atol=1.e-5,rtol=1.e-6)
    return dict(right=int(chosen.eq(y).sum()),wrong=int(chosen.eq(z).sum()),
                early=int((chosen.eq(y)&(y<z)).sum()),late=int((chosen.eq(y)&(y>z)).sum()),
                total=len(y),answers=chosen.tolist(),correct=chosen.eq(y).int().tolist())


def build(h,i,phase):
    data.check(h)
    t0=monotonic()
    assert phase in ("fit","repeat")
    base=home(h,i)
    rows,meta=activity(h,i)
    small,signature=openings(i,False)
    fresh,test=openings(i,True)
    meta.update(practice=signature,fresh=test,epochs=EPOCHS,batch=BATCH,rate=RATE)
    proof=dict(spec=meta,arms={})
    for a in (*c.ARMS,"inspect"):
        data.free(h)
        m,score=train_one(i,a,small if a=="inspect"else rows)
        if a=="inspect":score.update(location=resolve(m,fresh))
        file=base/(a+".f32")
        if phase=="fit":fit.save(file,fit.native_bytes(m))
        assert w.digest(file)==score["after"]
        other=c.make(i,a)
        w.load_flat(file,other,other.count,score["after"])
        assert w.flat(m)==w.flat(other)
        proof["arms"][a]=score
        print("SOURCEVIEW",phase,i,a,score["updates"],score["last"],round(monotonic()-t0,2),flush=True)
    if phase=="repeat":assert proof==w.read(base/"fit.json")["proof"]
    fit.write(base/(phase+".json"),dict(proof=proof,seconds=monotonic()-t0))
    print("Verified fit",i,phase,w.stamp(proof),flush=True)


if __name__=="__main__":build(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
