"""TENOR. Learn, restore and replay a single held intention at different extents."""
from pathlib import Path
from time import monotonic
import os
import sys
os.environ.setdefault("RAYON_NUM_THREADS","1")
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tenor_cell as c
import tenor_cases as deck
import replyformr_fit as earlier
from replyform_fit import w,data,fit,tokenizer,options,cases,EPOCHS,BATCH,RATE,SALT
from seafold_read import freeze


def directory(h,i):
    assert i in (1,2,3)
    return h/f"v2tenor{i}"


def files():
    return {**earlier.files(),**{n:w.digest(Path(__file__).with_name(n+".py"))
            for n in ("tenor_cases","tenor_cell","tenor_fit")}}


def practice(i,tok,table):
    samples=list(deck.lessons(i))
    question=[]
    scope=[]
    parts=[]
    steps=[]
    counts=[]
    series=[]
    span=[]
    for j,(prompts,text,ends,d)in enumerate(samples):
        ids,cut=options(tok,text,ends)
        rows=c.original.rows(table,ids)
        other=c.original.rows(table,cases.pack(tok,d[1]))
        sizes=[*cut,len(rows),len(other)]
        span.append(sizes)
        assert all(z>0 for z in sizes)
        for k,(q,n)in enumerate(zip((*prompts,d[0]),sizes,strict=True)):
            question.append(q)
            scope.append(min(k,3))
            a=np.zeros(n,np.float32)
            if k<3:a[-1]=1.
            counts.append(a)
            steps.append(rows[:n]if k<4 else other)
            series.append(n)
    x=c.original.meaning(question)
    local=torch.from_numpy(np.concatenate(steps))
    lengths=torch.tensor(series)
    locations=torch.arange(len(x)).repeat_interleave(lengths)
    gold=torch.from_numpy(np.concatenate(counts))
    labels=torch.tensor(scope)
    assert x.shape==(5120,512)and local.shape==(len(gold),16)
    assert len(locations)==len(gold)and int(gold.sum())==3072
    intervals=[0,*lengths.view(-1,5).sum(-1).cumsum(0).tolist()]
    assert len(intervals)==1025 and intervals[-1]==len(gold)
    parts=[torch.arange(start,end) for start,end in zip(intervals,intervals[1:])]
    cfg=dict(course=w.stamp(samples),questions=w.stamp(question),order=w.stamp(span),offered=len(gold),
          exposure=np.sum(span,0).tolist(),positive=int(gold.sum()),posts=len(x),input=freeze(x),
          traces=freeze(local),durations=freeze(labels),onsets=freeze(locations),targets=freeze(gold))
    return (x,local,locations,gold,labels,parts),cfg


def learn(i,arm,task):
    net=c.make(i,arm)
    x,y,position,truth,labels,parts=task
    origin=w.flat(net)
    swap=""
    if arm=="scrambled":
        z=torch.randperm(len(x),generator=torch.Generator().manual_seed(SALT+i+77))
        x=x.index_select(0,z)
        swap=freeze(z)
    balance=(len(truth)-truth.sum())/truth.sum()
    opt=torch.optim.Adam(net.parameters(),lr=RATE,foreach=False)
    gen=torch.Generator().manual_seed(SALT+i+10)
    steps=[]
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(parts),generator=gen).split(BATCH):
            sel=torch.cat([parts[q]for q in batch])
            starts=(5*batch[:,None]+torch.arange(5)).flatten()
            ranks=torch.empty(len(labels),dtype=torch.long)
            ranks[starts]=torch.arange(len(starts))
            who=ranks[position[sel]]
            assert torch.equal(starts[who],position[sel])
            opt.zero_grad(set_to_none=True)
            loss,p,extra=net.loss(x[starts],y[sel],who,truth[sel],labels[starts],balance)
            assert torch.isfinite(loss)
            loss.backward()
            strength=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if not steps:
                assert all(t.grad is not None for t in net.parameters())
                inert={k:t.numel()for k,t in net.named_parameters()if not t.grad.abs().sum()}
                assert inert==({"question.weight_hh":192}if arm=="gru"else {})
            if arm=="gru":
                # The gate runs once per question from zero. Its previous
                # state matrix is present but receives no gradient.
                assert not net.question.weight_hh.grad.count_nonzero()
            opt.step()
            steps.append([float(loss.detach()),float(extra.detach()),float(strength),
               int(((p.detach()>=.5)==truth[sel]).sum()),len(sel)])
    assert origin!=w.flat(net)and len(steps)==512 and sum(s[-1]for s in steps)==len(y)*EPOCHS
    return net.eval().requires_grad_(False),dict(initial=origin,final=w.flat(net),shuffle=swap,
                   params=net.count,trace=steps,balance=float(balance),inert=inert)


def offered(i,where):
    if where=="triple":return list(cases.deck(i,True))
    if where=="four":return list(deck.r.extra(i))
    assert where=="transfer"
    return list(deck.transfer(i))


def serial(net,z,ids,table,baseline):
    # Persist and reload the actual local quantities at an arbitrary
    # prefix, including the previous proposal and the held drive.
    a=c.original.EMPTY
    restored=False
    start=freeze(z)
    decided=-1
    cut=max(1,len(ids)//3)
    for j,n in enumerate(ids):
        if j==cut:
            snap=z.contiguous().numpy().astype("<f4").tobytes()
            z=torch.from_numpy(np.frombuffer(snap,dtype="<f4").copy()).reshape_as(z)
            a=c.original.Live(*list(a))
            restored=True
        pulse,a=c.original.proposals(table,a,n)
        if pulse is not None:
            take=net.probability(z,torch.tensor(pulse)[None,:])
            assert abs(float(take)-float(baseline[j-1]))<=1.e-5
            if decided<0 and take>=.5:decided=j
    assert freeze(z)==start and restored
    return decided


@torch.no_grad()
def check(i,nets,tok,table,where):
    rows=offered(i,where)
    calls=[]
    for j,(prompts,text,ends,_)in enumerate(rows):
        ids,cut=options(tok,text,ends)
        y=torch.from_numpy(c.original.rows(table,ids))
        words=c.original.meaning(prompts)
        if len(prompts)==4:cut.append(-1)
        tests={}
        for a,net in nets.items():
            z=net.store(words)
            assert z.size(1)==(24 if a=="joint"else 4)
            p=net.probability(z.repeat_interleave(len(y),0),y.repeat(len(z),1)).view(len(z),len(y))
            assert torch.isfinite(p).all()
            answers=[c.original.cuts(r.numpy())for r in p]
            if j<4:
                for k,q in enumerate(z):
                    assert answers[k]==serial(net,q[None],ids,table,p[k])
            mark=dict(chosen=answers,belief=z.argmax(1).tolist()if a!="joint"else [-1]*len(z))
            if len(z)==4:
                def move(to,donor):
                    # Identical text, all local state and proposed pieces unchanged.
                    # Replace just the retained question drive.
                    one=z[to:to+1].clone()
                    if donor is None:one.zero_()
                    else:one.copy_(z[donor:donor+1])
                    return c.held(net,one,y)
                u,v=move(0,3),move(3,0)
                assert (v,u)==(answers[0],answers[3])
                assert move(0,0)==answers[0] and move(3,3)==answers[3]
                mark.update(short_to_long=u,long_to_short=v,off=move(0,None))
            tests[a]=mark
        calls.append(dict(j=j,truth=cut,n=len(ids),article=int(" the "in ends[1]),
                        questions=w.stamp(prompts),body=w.stamp(text),scores=tests))
    return dict(deck=w.stamp(rows),rows=calls)


def train(h,i,phase):
    assert phase in ("fit","repeat")
    data.check(h)
    start=monotonic()
    p=directory(h,i)
    p.mkdir(exist_ok=True)
    tok=tokenizer(h)
    table=c.original.sensor(tok)
    prev=earlier.location(h,i)
    old=w.read(prev/"fit.json")["proof"]
    assert old==w.read(prev/"repeat.json")["proof"] and old["spec"]["files"]==earlier.files()
    task,spec=practice(i,tok,table)
    report=dict(spec=dict(**spec,seed=i,files=files(),epochs=EPOCHS,batch=BATCH,rate=RATE,
                 parent=w.digest(prev/"fit.json"),recheck=w.digest(prev/"repeat.json")),arms={},held={})
    nets={}
    for a in c.MODES:
        data.free(h)
        net,stats=learn(i,a,task)
        dest=p/(a+".f32")
        if phase=="fit"and not dest.exists():fit.save(dest,fit.native_bytes(net))
        n=c.make(i,a)
        w.load_flat(dest,n,n.count,stats["final"])
        assert w.flat(n)==stats["final"]
        nets[a]=n.requires_grad_(False).eval()
        report["arms"][a]=stats
        print("TENOR",i,phase,a,round(monotonic()-start,1),flush=True)
    assert report["arms"]["joint"]["initial"]==old["arms"]["both"]["initial"]
    assert len({report["arms"][a]["initial"]for a in ("latent","taught","scrambled")})==1
    for where in ("triple","four","transfer"):
        report["held"][where]=check(i,nets,tok,table,where)
    assert report["held"]["triple"]["deck"]==old["triple"]["both"]["deck"]
    assert report["held"]["four"]["deck"]==old["four"]["deck"]
    if phase=="repeat":assert report==w.read(p/"fit.json")["proof"]
    fit.write(p/(phase+".json"),dict(proof=report,seconds=monotonic()-start))
    print("Verified",i,phase,w.stamp(report),round(monotonic()-start,1),flush=True)


if __name__=="__main__":train(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
