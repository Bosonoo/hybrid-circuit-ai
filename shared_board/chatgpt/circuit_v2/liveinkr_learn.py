"""LIVEINKR. Keep the course and writing skill, vary practice at the start of a visit."""
from pathlib import Path
from dataclasses import replace
import sys
import hashlib
import re
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagecall_run as old
from pagecall_run import task,cell,probe
from pagecall_exam import body,observe,unfold,spell
from sourcebook_learn import training_data
from sourcebook_cell import State
from seating_learn import loss
from nearline_cell import display

W=task.prior
SALT=89173021
STEPS=600
BATCH=32
RATE=.001
ARMS=("frozen","short","matched")
ASK=(
 "Write about a teacher with a compass. Choose your own name.",
 "A student finds a hat. Give the student a name and write a tale.",
 "Please write a story about a poet with a kite. Pick a name.",
 "Choose a name for your character and tell a long story.",
 "Tell me about a baker with a book. Make up a name for them.",
 "Pick a name first. Write a long story about an actor with a cat.")
UNSEEN=(
 "Make up a story about an artist and a drum. Pick the name.",
 "A cook loses a dog. Tell the story and choose a name.",
 "Write a tale about a vet and a lamp. Name the character.",
 "Name your character and write a story about a farmer with a pen.")


def opening(s):
    # Behaviour of LIVEINK's three-word contact on short practice openings.
    a=list(re.finditer("[A-Za-z]+",s))
    n=a[2].end()+1 if len(a)>=3 else len(s)
    return s[:min(n,64)]


def lock():
    assert old.LOCK==task.check()
    assert not {W.words(t) for t in ASK}&{W.words(t) for t in UNSEEN}
    assert all(len(body.symbols(t))<=16 and len(t)<=68 for t in (*ASK,*UNSEEN))
    assert BATCH%4==0
    for p in task.PANELS:
        for t in task.held(p):
            assert body.symbols(opening(t.history[0]))[0]==t.target[0]
    return hashlib.sha256(repr((old.LOCK,SALT,ASK,UNSEEN,STEPS,BATCH,RATE,ARMS)).encode()).hexdigest()


def experience(i):
    rng=np.random.default_rng(SALT+i)
    words=np.random.default_rng(SALT+1009*i)
    scene=np.random.default_rng(SALT+53*i)
    for step in range(1,STEPS+1):
        trials=W.widen(W.orig.batch(rng,"train",BATCH,step),words,True,True)
        batch=[]
        prefix=[]
        # Random assignment within a step. Opposite histories always stay together.
        keys=set(scene.permutation(BATCH//2)[:BATCH//4].tolist())
        for j,t in enumerate(trials):
            if j%2==0:
                owner=ASK[scene.integers(len(ASK))]
            first=t.history[0]
            mini=j//2 in keys
            batch.append(replace(t,history=("",owner,opening(first) if mini else first,*t.history[1:])))
            prefix.append(mini)
        yield batch,torch.tensor(prefix)


def after_prefix(s,mask):
    return State(s.volts*mask[:,None],s.values*mask[:,None,None])


def objective(net,bundle,mask):
    x,counts,q,ordinary=bundle
    b,d=counts.shape[:2]
    z,a=net.sense(x)
    z=z.reshape(b,d,-1)
    a=a.reshape(b,d,body.ROWS+1,body.LIMIT)
    s=net.empty(b,5)
    for k in range(d-1):
        s=net.charge(z[:,k],a[:,k],counts[:,k],body.SELF if k in (0,2) else body.OWNER,s)
        if k==1:
            s=after_prefix(s,mask)
    shown=torch.bmm(a[:,-1,body.ROWS:],counts[:,-1]).squeeze(1)
    cue=net.sense(q)[0]
    r=net.decide(cue,unfold(s,5)).reshape(b,5,-1)
    paths=torch.cat((ordinary.unsqueeze(2),shown.unsqueeze(2),s.values.transpose(1,2)),2)
    return loss(r*paths,False)


def learn(net,i,mode,steps=STEPS):
    assert mode in ARMS
    if mode=="frozen":
        return net.eval().requires_grad_(False),[]
    net.train().requires_grad_(True)
    # The local word features are also used by NEARLINE. Freeze them and the
    # fifth, display-only query row so the same page always gives the same read.
    net.local.requires_grad_(False)
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=RATE,foreach=False)
    records=[]
    summary=[]
    for u,(rows,mask) in enumerate(experience(i),1):
        opt.zero_grad(set_to_none=True)
        bundle=training_data(rows,None)
        if mode=="short":
            mask=torch.zeros_like(mask)
        error=objective(net,bundle,mask)
        error.backward()
        net.location.weight.grad[-1].zero_()
        net.location.bias.grad[-1].zero_()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        records.append([float(error.detach()),float(g),len(bundle[0])+len(bundle[2]),
                     int(bundle[0][...,-1].sum()+bundle[2][...,-1].sum())])
        if u%100==0 or u==steps:
            loss_sum,norm,lines,words=np.array(records).sum(0)
            summary.append(dict(step=u,batch=BATCH,n=len(records),loss=float(loss_sum/len(records)),
                 grad=float(norm/len(records)),surfaces=int(lines),words=int(words)))
            records=[]
        if u==steps:
            break
    assert u==steps and all(torch.isfinite(p).all() for p in net.parameters())
    return net.eval().requires_grad_(False),summary


def before(net,rows,warm,damage=False,training=False):
    n=len(rows)
    s=net.empty(n)
    if warm:
        requests=ASK if training else UNSEEN
        s=net.tick(*observe([""]*n),body.SELF,s)[0]
        s=net.tick(*observe([requests[j//2%len(requests)] for j in range(n)]),body.OWNER,s)[0]
    for k,events in enumerate(zip(*(r.history for r in rows),strict=True)):
        raw=[opening(t) for t in events] if k==0 and warm else events
        s=net.tick(*observe(raw),body.OWNER if k else body.SELF,s)[0]
        if k==0 and damage:
            s=State(s.volts,s.values*0)
    z=net.sense(torch.from_numpy(np.stack([body.features(q) for r in rows for q in r.questions])))[0]
    u=unfold(s,5)
    p=net.decide(z,u)
    v=torch.bmm(p[:,None,2:],u.values).squeeze(1)
    return p,v


def eyes(net,head,rows,attribute):
    lines=[getattr(r,attribute) for r in rows]
    return np.repeat(spell(display(net,*observe(lines),"joint",head)),5)


def valid_options(net,head,rows,p,v):
    # Examiner only. No answer or file text is available to the deciding cell.
    route=net.route(p)
    pre=spell(v)
    goal=np.array([s for r in rows for s in r.target])
    page=eyes(net,head,rows,"shown")
    own=np.where(route==0,"",np.where(route==1,page,pre))
    channels=(np.arange(len(own))%5!=3)|(route.numpy()==1)
    prior=(goal==own)&channels
    return route,prior,goal==page,np.array(pre),goal,page


def calibrate(net,head,i):
    seen=[]
    for rows in task.practice(i):
        for damage in (False,True):
            p,v=before(net,rows,True,damage,True)
            j,prior,page,_,_,_=valid_options(net,head,rows,p,v)
            eligible=j==2
            y=torch.from_numpy(page.astype(float)-prior)
            seen.append((p[eligible],v[eligible],y[eligible]))
    p,v,y=[torch.cat(x) for x in zip(*seen,strict=True)]
    rng=torch.Generator().manual_seed(SALT+819*i)
    mixed=y[torch.randperm(len(y),generator=rng)]
    data=cell.contacts(p,v)
    weights={k:cell.calibrate(x,y if k!="sham" else mixed) for k,x in data.items()}
    info=dict(n=len(y),helps=int((y>0).sum()),hurts=int((y<0).sum()),neutral=int((y==0).sum()))
    return weights,info
