"""SCROLLBACK. Supervise a route from the available evidence summaries alone."""
from pathlib import Path
from random import Random
from time import monotonic
from hashlib import sha256
import sys
import os
import numpy as np
import torch
from torch.nn.functional import cross_entropy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scrollback_cell as c
import storymarkr_cases as cues
import storymark_fit as parent
from storymark_fit import weights,room,w,code,stamp,save

BATCH=64
STEPS=768
RATE=.005
SHORT=("Hello.","Hi.","Welcome.","It was a very long day.","All right.","I am here.","I can help.")
RANDOM=758910


def files():
    return {**parent.files(),**{n:w.digest(Path(__file__).with_name(n+".py"))for n in
           ("scrollback_fit","scrollback_cell","storymarkr_cases")}}


def place(h,i):
    return h/f"v2scrollback{i}"


def plans(i):
    r=Random(i+RANDOM)
    for j,(_,body,_,obj)in enumerate(cues.practice(i)):
        recent=[r.choice(SHORT)for _ in range(r.randrange(3))]if j%3 else []
        earlier=[r.choice(SHORT)for _ in range(r.randrange(3))]
        yield ""if j%4==1 else recent[0]if recent else body,recent+[body]+earlier,obj


def held():
    for j,q,page,peer,mode,obj,other in cues.extra():
        if mode==2:yield "Hello!",["Hello!",page,"I am ready."],obj


def views(sentence):
    at=0
    while True:
        yield sentence[at:at+c.PAGE]
        if at+c.PAGE>=len(sentence):break
        at+=c.STRIDE


def rows(carry,book):
    def has(s):return bool(set(cues.SUBJECTS)&set(cues.facts.words(s)))
    for j,word in enumerate(book):
        pages=list(views(word))
        for k,window in enumerate(pages):
            more,earlier=k+1<len(pages),j+1<len(book)
            target=1 if has(carry)else 2 if has(window)else 3 if more else 4 if earlier else 0
            yield window,more,earlier,target
            if target not in c.LOOK:return


@torch.no_grad()
def build(source,bank,decoder):
    bundles=[list(rows(carry,pages))for carry,pages,_ in source]
    width=max(map(len,bundles))
    n=len(source)
    key=np.full((n,width),-1,np.int64)
    existence=torch.zeros(n,width,2)
    values={}
    def use(s):
        if s not in values:values[s]=len(values)
        return values[s]
    index=np.zeros_like(key)
    past=[]
    for j,(carry,books,goal)in enumerate(source):
        past.append(use(carry))
        for k,(msg,m,a,y)in enumerate(bundles[j]):
            key[j,k]=y
            index[j,k]=use(msg)
            existence[j,k,0]=m
            existence[j,k,1]=a
        assert goal==12 or any(r[-1]in (1,2)for r in bundles[j])
    y=decoder.device(torch.tensor(np.array([bank.eyes(q)for q in values]))).softmax(1)
    pages=y[index]
    echo=y[past][:,None,:].expand(-1,width,-1)
    x=c.inputs(echo.flatten(0,1),pages.flatten(0,1),existence.flatten(0,1)).view(n,width,c.WIDTH)
    return x,torch.from_numpy(key),pages.argmax(2),echo.argmax(2)


def scan(net,x):
    h=x.new_zeros(len(x),net.width)
    replies=[]
    for u in x.unbind(1):
        h,raw=net(h,u)
        replies.append(raw)
    return torch.stack(replies,1)


def fit(i,kind,train,schedule,perm):
    net=c.make(i,kind)
    initial=sha256(weights(net)).hexdigest()
    opt=torch.optim.Adam(net.parameters(),lr=RATE,foreach=False)
    x,t,_,_=train
    if kind=="shuffle":
        t=t.clone()
        t[t>=0]=t[t>=0][perm]
    losses=[]
    for j,b in enumerate(schedule):
        opt.zero_grad(set_to_none=True)
        z=scan(net,x[b])
        loss=cross_entropy(z.flatten(0,1),t[b].flatten(),ignore_index=-1)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append([j+1,float(loss.detach()),float(norm)])
    return net.eval(),initial,losses


@torch.no_grad()
def check(net,data,targets):
    x,t,vis,echo=data
    choices=scan(net,x).argmax(2)
    records=[]
    for j,obj in enumerate(targets):
        answer=-1
        trail=[]
        reference=[]
        agree=True
        for k,step in enumerate(t[j].tolist()):
            if step<0:break
            a=int(choices[j,k])
            trail.append(a)
            reference.append(step)
            if a!=step:
                agree=False
                break
            if a==0:answer=12
            if a==1:answer=int(echo[j,k])
            if a==2:answer=int(vis[j,k])
        records.append(dict(case=j,actions=trail,expected=reference,goal=obj,answer=answer,
                      route=int(agree),passed=int(agree and answer==obj)))
    return records


def load(h,i,a):
    root=place(h,i)
    proof=w.read(root/"fit.json")["proof"]
    assert w.read(root/"repeat.json")["proof"]==proof and proof["files"]==files()
    raw=(root/(a+".f32")).read_bytes()
    assert sha256(raw).hexdigest()==proof["models"][a]["after"]
    net=c.make(i,a)
    v=torch.from_numpy(np.frombuffer(raw,"<f4").copy())
    assert len(v)==net.n
    torch.nn.utils.vector_to_parameters(v,net.parameters())
    assert weights(net)==raw
    return net.eval().requires_grad_(False),proof


def run(h,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)and phase in ("fit","repeat","check")
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    start=monotonic()
    room(h)
    root=place(h,i)
    bank,base=parent.lexicon(h,i)
    reader,prior=parent.load(h,i,"rc")
    assert prior["parent"]==base
    source=list(plans(i))
    test=list(held())
    assert len(source)==6144 and len(test)==192
    train=build(source,bank,reader)
    exam=build(test,bank,reader)
    x,t,*_=train
    support=(t>=0).sum()
    counts=torch.bincount(t[t>=0],minlength=5)
    assert min(counts)>0
    g=torch.Generator().manual_seed(1427621+i)
    schedule=torch.randint(len(t),(STEPS,BATCH),generator=g)
    perm=torch.randperm(int(support),generator=g)
    spec=dict(seed=i,files=files(),lessons=len(t),source=code(source),test=code(test),steps=STEPS,
        rate=RATE,batch=BATCH,series=stamp(schedule.numpy()),shuffle=stamp(perm.numpy()),parent=base,
        decoder=prior["models"]["rc"]["after"],counts=counts.tolist(),width=t.shape[1],levels=stamp(x.numpy()),
        targets=stamp(t.numpy()),exam=stamp(exam[0].numpy()),models={})
    print("SCROLLBACK",i,phase,spec["counts"],spec["width"],spec["test"],flush=True)
    if phase=="check":return
    root.mkdir(exist_ok=True)
    rev=phase=="repeat"
    for kind in reversed(c.ARMS)if rev else c.ARMS:
        net,before,losses=fit(i,kind,train,schedule,perm)
        after=save(root/(kind+".f32"),weights(net),rev)
        results=check(net,exam,[q[-1]for q in test])
        passed=sum(x["passed"]for x in results)
        spec["models"][kind]=dict(before=before,after=after,n=net.n,loss=losses,results=results,passed=passed)
        print("virtual",i,phase,kind,passed,net.n,round(monotonic()-start,1),flush=True)
    name=root/(phase+".json")
    if rev:assert w.read(root/"fit.json")["proof"]==spec
    if name.exists():assert w.read(name)["proof"]==spec
    else:w.write(name,dict(proof=spec,seconds=monotonic()-start))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
