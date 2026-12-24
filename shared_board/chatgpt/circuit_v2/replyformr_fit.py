"""REPLYFORMR. Two-by-two cross on the preregistered curricula."""
from pathlib import Path
from time import monotonic
import os
import sys
os.environ.setdefault("RAYON_NUM_THREADS","1")
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import replyform_fit as parent
import replyformr_cases as lessons
from replyform_fit import cases,c,w,fit,data,tokenizer,options,EPOCHS,BATCH,RATE,SALT

VARIANTS=("both","wording","late")
ALSO=("unrelated","gru")


def location(h,i):
    assert i in (1,2,3)
    return h/f"v2replyformr{i}"


def files():
    return {**parent.files(),**{n:w.digest(Path(__file__).with_name(n+".py"))for n in
                ("replyformr_cases","replyformr_fit","lampdesk_cases")}}


def practice(tok,table,i,arm):
    broad=arm in ("both","wording")
    hard=arm in ("both","late")
    groups=[(v if broad else x,t,e,c1 if hard else c0)for x,v,t,e,c0,c1 in lessons.courses(i)]
    choose=np.random.default_rng(SALT+101+i)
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
        b=lessons.position(k,candidates,choose)if hard else int(rng.integers(len(candidates)))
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


def kit(part):
    return {"intent":part["both"],"unrelated":part["unrelated"],"gru":part["gru"]}


def offered(i,models,tok,table):
    rows=list(lessons.extra(i))
    choices=[]
    for j,(requests,text,ends,_)in enumerate(rows):
        ids,when=options(tok,text,ends)
        scores=[c.choose(kit(models),table,q,ids)for q in requests]
        choices.append(dict(j=j,gold=when+[-1],turns=scores))
    return dict(deck=w.stamp(rows),scores=choices)


def view(i,models,tok,table):
    out={}
    for mode in VARIANTS:
        chosen=dict(kit(models),intent=models[mode])
        score=parent.held(i,chosen,tok,table)
        out[mode]=score
    return out


def train(h,i,phase):
    data.check(h)
    assert phase in ("fit","repeat")
    t0=monotonic()
    tok=tokenizer(h)
    table=c.sensor(tok)
    dest=location(h,i)
    dest.mkdir(exist_ok=True)
    earlier=parent.directory(h,i)
    proof=w.read(earlier/"fit.json")["proof"]
    assert proof==w.read(earlier/"repeat.json")["proof"]and proof["spec"]["files"]==parent.files()
    past=proof["spec"]
    check=practice(tok,table,i,"original")
    assert all(past[k]==v for k,v in check[-1].items())
    assert all(torch.equal(u,v)for u,v in zip(check[:4],parent.practice(tok,table,i)[:4],strict=True))
    spec=dict(seed=i,files=files(),old=w.digest(earlier/"fit.json"),rate=RATE,batch=BATCH,epochs=EPOCHS)
    report=dict(spec=spec,arms={},lessons={})
    models={}
    for arm in (*VARIANTS,*ALSO):
        data.free(h)
        kind=arm if arm in VARIANTS else "both"
        task=practice(tok,table,i,kind)
        assert all(task[-1][key]==past[key]for key in ("groups","examples","positive","exposures"))
        assert torch.equal(task[2],check[2]) and torch.equal(task[3],check[3])
        if kind=="wording":assert torch.equal(task[1],check[1])and not torch.equal(task[0],check[0])
        report["lessons"][arm]=task[-1]
        family=arm if arm in ALSO else "intent"
        net,stats=parent.learn(i,family,task)
        assert stats["initial"]==proof["arms"][family]["initial"]
        report["arms"][arm]=stats
        file=dest/(arm+".f32")
        if phase=="fit":fit.save(file,fit.native_bytes(net))
        layer=c.make(i,family)
        w.load_flat(file,layer,layer.count,stats["final"])
        models[arm]=layer.eval().requires_grad_(False)
        print("REPLYFORMR",i,phase,arm,round(monotonic()-t0,1),flush=True)
    report["triple"]=view(i,models,tok,table)
    for v in report["triple"].values():assert v["deck"]==proof["held"]["deck"]
    report["four"]=offered(i,models,tok,table)
    if phase=="repeat":assert report==w.read(dest/"fit.json")["proof"]
    fit.write(dest/(phase+".json"),dict(proof=report,seconds=monotonic()-t0))
    print("Verified",i,phase,w.stamp(report),flush=True)


if __name__=="__main__":train(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
