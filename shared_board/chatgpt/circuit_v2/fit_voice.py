"""Teacher-only phase labels and contact fit. The deployed current is in voice.py."""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
import random
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F
import assembly
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
from letter_probe import alphabet
import quill_world as q
import recall_test as r
import release
from trainer import now
from visit_full import fp,write
from voice import Voice,VoiceCore,signal,PLACES,SYMBOLS,GATES,VOCAB


ORDER=20400043
BATCH=16
RIDGE=.001
STAGE="rehearse_voice"


def miniatures():
    # Sample an ordering within the practice set only. The held spellings
    # never enter the kernel, centring constants or symbol column labels.
    train=[name for name,_,test in alphabet() if not test]
    rng=random.Random(ORDER)
    rng.shuffle(train)
    paintings,_=q.catalog()
    assert len(train)==379 and not set(train)&set(r.NAMES)
    for i in range(0,len(train),BATCH):
        j=i//BATCH
        names=train[i:i+BATCH]
        yield names,j%2==1,j%4//2,rng.choice(paintings),("right","middle")[j%2],True
    # Contrast with four-letter values. No phase or spelling target here.
    yield q.PRACTICE,False,1,rng.choice(paintings),"right",False


def teacher(names,correction,mode,shape,side,positive):
    n=len(names)
    repeat=lambda pair:[pair]*n
    tag=3 if positive else 0
    yield repeat(q.PREFIX),0
    if correction:
        others=names[1:]+names[:1]
        yield q.tell(others,"dog",0),tag
    yield q.tell(names,"dog",mode,correction),tag
    yield q.question(names,"dog",mode),tag
    (ink,draw),(cup,where)=q.picture(shape),q.ball(side)
    yield repeat(ink),0
    yield repeat(cup),0
    yield q.question(names,"dog",1-mode),tag
    yield repeat(draw),0
    yield repeat(where),0


def chunks(rows,n):
    # The final symbol of an input segment forecasts the following letter.
    # End a segment there to observe the actual *current* G, not the future.
    dw=release.legacy().dw
    lines=["Q: "+a+"\nA: "+b+"\n" for a,b in rows]
    values=torch.tensor([dw.encode(t).tolist() for t in lines],dtype=torch.long)
    if n:
        assert all(dw.decode(seq[-n-2:-2].tolist())==s[-n-2:-2]
                   for seq,s in zip(values,lines,strict=True))
    length=values.shape[1]
    positions={length-2-n+k:k for k in range(n)}
    begin=0
    for end in [*positions,length]:
        while begin<end:
            stop=min(begin+32,end)
            place=positions.get(stop)
            label=values[:,stop] if place is not None else None
            yield values[:,begin:stop],place,label
            begin=stop


class Phase:
    def __init__(self):
        self.samples=[0,0]
        self.xx=torch.zeros(2,GATES+1,GATES+1,dtype=torch.float64)
        self.xy=torch.zeros(2,GATES+1,PLACES,dtype=torch.float64)

    def learn(self,read,where):
        values=F.pad(read.double(),(0,1),value=1.)
        def take(k,v):
            if len(v)==0:
                return
            self.xx[k].addmm_(v.T,v)
            self.samples[k]+=len(v)
            if k==1:
                self.xy[k,:,where]+=v.sum(0)
        if where is not None:
            take(1,values[:,-1])
            values=values[:,:-1]
        take(0,values.flatten(0,1))

    def solve(self):
        xx,xy=(sum(part[j]/(2*amount) for j,amount in enumerate(self.samples))
               for part in (self.xx,self.xy))
        # Weighted centring avoids regularising the bias.
        mx=xx[-1,:-1]
        my=xy[-1]
        a=xx[:-1,:-1]-torch.outer(mx,mx)
        b=xy[:-1]-torch.outer(mx,my)
        reg=RIDGE*a.trace()
        w=torch.linalg.solve(a+reg*torch.eye(len(mx),dtype=a.dtype),b)
        return w.T.float(),(my-mx @ w).float(),float(reg)


def spelling(x,y):
    ports,target=torch.unique(y,sorted=True,return_inverse=True)
    assert len(ports)==SYMBOLS
    centered=x.double()
    mean=centered.mean(0)
    centered-=mean
    desired=F.one_hot(target,SYMBOLS).double()
    base=desired.mean(0)
    gram=centered @ centered.T
    reg=RIDGE*gram.diagonal().mean()
    gram.diagonal().add_(reg)
    weights=centered.T @ torch.linalg.solve(gram,desired-base)
    bias=base-mean @ weights
    predictions=(centered @ weights+base).argmax(1)
    return weights.T.float(),bias.float(),ports,dict(n=len(x),exact=int((predictions==target).sum()),
                    regulariser=float(reg),symbols=ports.tolist())


def survey(net,folder):
    drive=[[] for _ in range(PLACES)]
    labels=[[] for _ in range(PLACES)]
    gate=Phase()
    digest=hashlib.sha256()
    steps=0
    names=[]
    for i,course in enumerate(miniatures()):
        if course[-1]:
            names.extend(course[0])
        state=net.initial(len(course[0]))
        for rows,n in teacher(*course):
            for inp,place,truth in chunks(rows,n):
                digest.update(inp.numpy().tobytes())
                steps+=inp.numel()
                old=state.v4
                state,out,last=net(torch.zeros(*inp.shape,160),state,inp,torch.ones_like(inp,dtype=torch.bool))
                before=torch.cat((old[:,None],last[:,:-1]),1)
                gate.learn(signal(before,last,F.one_hot(inp,VOCAB).float()),place)
                if place is not None:
                    drive[place].append(state.links.clone())
                    labels[place].append(truth.clone())
        if i%4==0 or i==24:
            print("practice",i+1,steps,gate.samples,flush=True)
    assert len(set(names))==379
    fitted={}
    w,b,penalty=gate.solve()
    fitted.update({"core.eligible.weight":w,"core.eligible.bias":b})
    info=[]
    matrices=[]
    for i in range(PLACES):
        w,b,ports,facts=spelling(torch.cat(drive[i]),torch.cat(labels[i]))
        matrices.append((w,b,ports))
        info.append(facts)
        drive[i].clear()
    for name,items in zip(("projection","offset","ports"),zip(*matrices,strict=True),strict=True):
        fitted["core."+name]=torch.stack(items)
    assert sum(z["n"] for z in info)==gate.samples[1]
    assert sum(gate.samples)==steps
    score=dict(letters=info,stamps=gate.samples,teacher_digest=digest.hexdigest(),ticks=steps,
               unique=len(names),penalty=penalty,practice=names)
    ck.record(folder/"practice.json",score)
    return fitted,score


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    began=time.perf_counter()
    baseline,d=assembly.load(a.checkpoint,"cpu")
    parent=parent_check(a.checkpoint,"dock.json")
    seed=baseline.core.seed
    assert d["config"]["stage"]=="rehearse_dock" and seed==parent["seed"]
    cfg=replace(Config(**d["config"]),stage=STAGE,device="cpu")
    original=baseline.dimensions(baseline.initial(1))
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(stage=STAGE,seed=seed,checkpoint_parent=a.checkpoint,source=parent["sha256"],
        device="cpu",steps=0,solves=4,ridge=RIDGE,batch=BATCH,sampler=ORDER,
        labels="teacher-forced characters and three output locations",usd=0.,os_input=False)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,config=asdict(cfg)))
    fitted,proof=survey(baseline.core,folder)
    assert not set(fitted)&set(d["model"]) and all(torch.isfinite(v).all() for v in fitted.values())
    checkpoint=write(folder,"u001000",dict(d,model=dict(d["model"],**fitted),
                            config=asdict(cfg),stamp=cfg.stamp(),sources=src,assembly=meta))
    finish(baseline,d,original,meta,folder,proof,checkpoint,time.perf_counter()-began)


@torch.no_grad()
def finish(baseline,d,original,meta,folder,proof,checkpoint,training):
    started=time.perf_counter()
    seed=meta["seed"]
    candidate,loaded=assembly.load(checkpoint,"cpu")
    assert loaded["assembly"]==meta and loaded["stamp"]==Config(**loaded["config"]).stamp()
    fitted={k:v for k,v in loaded["model"].items() if k not in d["model"]}
    assert set(fitted)=={"core.eligible.weight","core.eligible.bias","core.projection","core.offset","core.ports"}
    assert all(torch.isfinite(t).all() for t in fitted.values())
    assert type(candidate) is Voice and isinstance(candidate.core,VoiceCore)
    dims=candidate.dimensions(candidate.initial(1))
    assert dims["state"]==original["state"]
    assert all(torch.equal(v,loaded["model"][k]) for k,v in d["model"].items())
    delta=dims["additions"]-original["additions"]
    assert delta==sum(z.numel() for z in fitted.values() if z.dtype==torch.float32)
    passive=baseline.core.initial(2)
    zero=torch.zeros(2,1,160)
    gap=ck.differences(baseline.core(zero,passive),candidate.core(zero,passive))
    assert gap==0.
    ck.record(folder/"voice.json",dict(**meta,checkpoint=checkpoint,sha256=fp(checkpoint),
        dimensions=dims,added=delta,columns=int(fitted["core.ports"].numel()),gap=gap,
        teacher=proof["teacher_digest"],verified=True,elapsed=training+time.perf_counter()-started,
        verification_sources=ck.source()))
    print(seed,proof["ticks"],delta,proof["letters"],flush=True)


@torch.no_grad()
def verify_saved(a):
    # A model was completely written and hashed before the first strict
    # readback exposed a missing inherited visual mixer in the constructor.
    # Verify those exact saved weights. Do not regenerate, modify or overwrite.
    torch.set_num_threads(1)
    folder=ck.private(a.name)
    assert not (folder/"voice.json").exists()
    settings=json.loads((folder/"settings.json").read_bytes())
    proof=json.loads((folder/"practice.json").read_bytes())
    checkpoint=ck.reference(folder/"u001000.pt")
    source=parent_check(a.checkpoint,"dock.json")
    baseline,d=assembly.load(a.checkpoint,"cpu")
    assert source["sha256"]==settings["source"] and a.checkpoint==settings["checkpoint_parent"]
    assert settings["stage"]==STAGE and source["seed"]==settings["seed"]
    meta={k:v for k,v in settings.items() if k not in ("at","config","sources")}
    original=baseline.dimensions(baseline.initial(1))
    # The duration of this recovery is reconstructed from the two private file timestamps.
    seconds=(folder/"u001000.pt").stat().st_mtime-(folder/"settings.json").stat().st_mtime
    assert 0<=seconds
    finish(baseline,d,original,meta,folder,proof,checkpoint,seconds)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--verify-saved",action="store_true")
    args=p.parse_args()
    (verify_saved if args.verify_saved else run)(args)
