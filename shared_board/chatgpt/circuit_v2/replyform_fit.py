"""REPLYFORM. Train on story openings, including late and early decisions."""
from pathlib import Path
from time import monotonic
import sys
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import replyform_cell as c
import replyform_cases as cases
from writelink_train import tokenizer,w,fit,data

EPOCHS=16
RATE=.003
BATCH=32
SALT=3807494


def directory(h,i):
    assert i in (1,2,3)
    d=h/f"v2replyform{i}"
    d.mkdir(exist_ok=True)
    return d


def files():
    return {n:w.digest(Path(__file__).with_name(n+".py"))for n in ("replyform_cases","replyform_cell",
            "replyform_fit","incharacter_lesson","incharacter_cases","sourceview_cell",
            "secondpost_cell","foreshadow_cases","towline_cases","writelink_train")}


def options(tok,opening,ends):
    seq=cases.pack(tok,opening)
    cut=[len(cases.pack(tok,t))for t in ends]
    assert 0<cut[0]<cut[1]<cut[2]<len(seq)
    for j,t in zip(cut,ends,strict=True):assert seq[:j]==cases.pack(tok,t)
    return seq,cut


def practice(tok,table,i):
    groups=list(cases.deck(i,False))
    rng=np.random.default_rng(SALT+i)
    cues=[]
    sizes=[]
    features=[]
    goal=[]
    for k,(requests,text,ends,control) in enumerate(groups):
        ids,cut=options(tok,text,ends)
        history=c.rows(table,ids)
        # Labels supervise the new end unit, never a replacement piece.
        count=0
        for order,when in zip(requests,cut,strict=True):
            cues.append(order)
            count+=when
            features.append(history[:when])
            label=np.zeros(when,dtype=np.float32)
            label[-1]=1
            goal.append(label)
        prompt,extra=control
        candidates=c.rows(table,cases.pack(tok,extra))
        assert len(candidates)>0
        b=int(rng.integers(len(candidates)))
        cues.append(prompt)
        features.append(candidates[b:b+1])
        goal.append(np.zeros(1,dtype=np.float32))
        sizes.append(1+count)
    assert len(cues)==4096 and len(sizes)==1024
    words=c.meaning(cues)
    steps=torch.from_numpy(np.concatenate(features))
    ok=torch.from_numpy(np.concatenate(goal))
    lens=torch.tensor([len(v)for v in features])
    which=torch.arange(len(cues)).repeat_interleave(lens)
    bounds=np.cumsum([0]+sizes).tolist()
    assert bounds[-1]==len(which)==len(steps)==len(ok)and ok.sum()==3072
    stats=dict(groups=len(groups),examples=len(steps),positive=int(ok.sum()),
               course=w.stamp(groups),questions=w.stamp(cues),exposures=w.stamp(sizes))
    return words,steps,which,ok,[torch.arange(a,b)for a,b in zip(bounds,bounds[1:])],stats


def learn(i,arm,observations):
    net=c.make(i,arm)
    before=w.flat(net)
    words,values,which,gold,parts,_=observations
    opt=torch.optim.Adam(net.parameters(),lr=RATE,foreach=False)
    positive=(len(gold)-gold.sum())/gold.sum()
    # Independent request assignment for the unrelated control.
    scramble=torch.randperm(len(words),generator=torch.Generator().manual_seed(SALT+77+i))
    if arm=="unrelated":words=words[scramble]
    rng=torch.Generator().manual_seed(SALT+10+i)
    series=[]
    for _ in range(EPOCHS):
        for g in torch.randperm(len(parts),generator=rng).split(BATCH):
            idx=torch.cat([parts[j]for j in g])
            opt.zero_grad(set_to_none=True)
            raw=net(words[which[idx]],values[idx])
            loss=F.binary_cross_entropy_with_logits(raw,gold[idx],pos_weight=positive)
            assert torch.isfinite(loss)
            loss.backward()
            strength=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            series.append([float(loss.detach()),float(strength),int(((raw.detach()>=0)==gold[idx]).sum()),len(idx)])
    assert series[0][1]>0 and w.flat(net)!=before and len(series)==512
    return net.requires_grad_(False).eval(),dict(initial=before,final=w.flat(net),trace=series,
                params=net.count,shuffle=w.stamp(scramble.tolist())if arm=="unrelated"else "")


def held(i,kit,tok,table):
    groups=list(cases.deck(i,True))
    score=[]
    for j,(q,t,ends,_)in enumerate(groups):
        seq,right=options(tok,t,ends)
        choices=[c.choose(kit,table,p,seq)for p in q]
        if j<8:
            # Alter every piece after the pending one. The decision on
            # this proposal and all earlier ones must be unchanged.
            for p,row in zip(q,choices,strict=True):
                for b in (2,right[1]+1):
                    prefix=c.choose(kit,table,p,seq[:b])
                    assert all(prefix[a]==(row[a]if row[a]<b else -1)for a in c.MODES)
        score.append(dict(j=j,gold=right,turns=choices))
    return dict(deck=w.stamp(groups),scores=score)


def train(h,i,phase):
    data.check(h)
    assert phase in ("fit","repeat")
    start=monotonic()
    d=directory(h,i)
    tok=tokenizer(h)
    sensor=c.sensor(tok)
    lesson=practice(tok,sensor,i)
    spec=dict(**lesson[-1],files=files(),seed=i,alphabet=w.ALPHABET,
              batch=BATCH,epochs=EPOCHS,clip=1,rate=RATE,features=c.D)
    proof=dict(spec=spec,arms={})
    kit={}
    for a in c.ARMS:
        data.free(h)
        net,proof["arms"][a]=learn(i,a,lesson)
        log=proof["arms"][a]
        p=d/(a+".f32")
        if phase=="fit":fit.save(p,fit.native_bytes(net))
        task=c.make(i,a)
        w.load_flat(p,task,task.count,log["final"])
        kit[a]=task.eval().requires_grad_(False)
        print("REPLYFORM",i,a,phase,log["trace"][-1],round(monotonic()-start,1),flush=True)
    proof["held"]=held(i,kit,tok,sensor)
    if phase=="repeat":assert proof==w.read(d/"fit.json")["proof"]
    fit.write(d/(phase+".json"),dict(proof=proof,seconds=monotonic()-start))
    print("Verified",i,phase,w.stamp(proof),flush=True)


if __name__=="__main__":train(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
