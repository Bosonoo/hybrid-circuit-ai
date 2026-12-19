"""Measure retained object information and its causal use in a single state.

No optimization. Alternatives are scored after the eight-piece greedy answer.
"""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from carry_cases import LAGS,ENDS,PARENTS,REVISED,N,EPS,QUESTION,PAUSE,cases,label
from galley_measure import materials
from book_train import store
from keyway_run import source
from book_rivet import Rivet


def batch(rows,left=False):
    width=max(map(len,rows))
    return torch.tensor([([0]*(width-len(v))+v if left else v+[0]*(width-len(v))) for v in rows])


def change(state,fn):
    return tuple(tuple(fn(v) for v in pair) for pair in state)


def flip(a):
    return a[torch.arange(a.size(0))^1]


def gap(state):
    # Largest absolute voltage gap for each counterfactual pair.
    return torch.stack([(z[0::2]-z[1::2]).abs().flatten(1).amax(1)
                        for row in state for z in row]).amax(0).tolist()


def substitute(state,zero=False):
    links,speaker=state[-1]
    assert links.shape==(N,6144) and not speaker.any()
    return state[:-1]+((torch.zeros_like(links) if zero else flip(links),speaker),)


def ask(reader,state,pieces):
    x=reader.net
    v,current=x(batch(pieces,True),state)
    head=v[:,-1]
    q=head
    step=current
    trace=[]
    for _ in range(ENDS):
        k=q.argmax(1)
        trace.append(k)
        z,step=x(k[:,None],step)
        q=z[:,0]
    guesses=[]
    for r in torch.stack(trace,1).tolist():
        stop=next((i for i,t in enumerate(r) if t<8),len(r))
        ended=stop<len(r) and r[stop]==3
        s=reader.decode(r[:stop])
        guesses.append((s,ended))
    return head,current,guesses


def probe(reader,head,state,targets):
    # For each identical pair evaluate both alternatives to their normal
    # terminator. With same two alternatives tokenization bias cancels in
    # the difference of margins across the two histories.
    opts=[reader.tokens(target)+[3] for target in targets]
    candidates=[opts[j] for k in range(N) for j in (k,k^1)]
    coded=batch(candidates)
    assert coded.size(1)<=ENDS
    expanded=change(state,lambda z:z.repeat_interleave(2,dim=0))
    after,_=reader.net(coded[:,:-1],expanded)
    y=torch.cat((head.repeat_interleave(2,dim=0)[:,None],after),1)
    scores=y.double().log_softmax(-1).gather(-1,coded.unsqueeze(-1)).squeeze(-1)
    valid=(coded>0)
    values=(scores*valid).sum(1).reshape(N,2)
    assert torch.isfinite(values).all()
    return values.tolist()


def check(reader,state,mode,lag):
    lines=cases()
    if mode=="repeat":
        q=[[1,*reader.tokens(line+" "+QUESTION),3,2] for _,_,line,_ in lines]
        # Different question lengths call for a scratch reset before the
        # complete restatement. This is an input-supplied upper diagnostic.
        state=None
        q=[[0]+row for row in q]
    else:
        q=[[1,*reader.tokens(QUESTION),3,2]]*N
        if mode=="reset":
            q=[[0]+row for row in q]
            state=None
        elif mode in ("swap","zero"):
            state=substitute(state,mode=="zero")
    head,new,guesses=ask(reader,state,q)
    values=probe(reader,head,new,[t for _,_,_,t in lines])
    out=[]
    for i in range(0,N,2):
        pair=values[i:i+2]
        delta=(pair[0][0]-pair[0][1]+pair[1][0]-pair[1][1])*.5
        if mode=="reset":
            assert abs(delta)<EPS and guesses[i]==guesses[i+1]
        out.append(dict(lag=lag,mode=mode,pair=i//2,delta=delta,logp=pair,
                  answers=[dict(digest=sha256(v.encode()).hexdigest(),ended=int(ended),
                                 exact=int(ended and v.lower().strip().rstrip(".!?")==lines[j][3]))
                           for j,(v,ended) in enumerate(guesses[i:i+2],i)]))
    return out


@torch.inference_mode()
def trial(reader):
    net=reader.net
    carry=isinstance(net,Rivet)
    persistent=carry and net.retain
    commands=batch([[0,1,*reader.tokens(s),3,2] for _,_,s,_ in cases()],True)
    noise=reader.tokens(PAUSE*36)[:max(LAGS)]
    assert len(noise)==max(LAGS)
    _,state=net(commands)
    first=state[-1][0].clone() if carry else None
    records=[]
    done=0
    for lag in LAGS:
        while done<lag:
            count=min(lag-done,64)
            seq=torch.tensor([noise[done:done+count]]*N)
            _,state=net(seq,state)
            done+=count
        if persistent:
            assert torch.equal(first,state[-1][0])
        _,rest=net(torch.full((N,1),3),state)
        if persistent:
            assert torch.equal(first,rest[-1][0])
        volatile=gap(rest[:-1] if carry else rest)
        stored=gap(rest[-1:]) if carry else [0.]*(N//2)
        modes=["live","reset","repeat"]+(["zero","swap"] if carry else [])
        for mode in modes:
            rows=check(reader,rest,mode,lag)
            records.extend(dict(x,other=volatile[k],links=stored[k]) for k,x in enumerate(rows))
    return dict(rows=records,has_bank=carry,fixed=persistent,noise_sha256=sha256(
                json.dumps(noise).encode()).hexdigest())


def run(root,family,seed,tuned=False):
    assert family in (REVISED if tuned else PARENTS)
    name=family+str(seed)
    d=root/("v2carry"+("tuned" if tuned else "parent")+name)
    path=d/"score.json"
    code={n:source(n) for n in ("carry_run","carry_cases","galley_measure","book_rivet","book_cell")}
    if path.exists():
        prior=json.loads(path.read_bytes())
        assert prior["test"]==label() and prior["code"]==code
        return
    start=time.monotonic()
    policy,reader=materials(root,family,seed,tuned)
    record=trial(reader)
    record.update(name=name,updated=tuned,seed=seed,code=code,weights=policy.proof["speech"],
                  test=label(),elapsed=time.monotonic()-start)
    d.mkdir(exist_ok=True)
    store(path,record)
    for lag in LAGS:
        at=[r for r in record["rows"] if r["lag"]==lag and r["mode"]=="live"]
        print(name,int(tuned),lag,sum(a["exact"] for r in at for a in r["answers"]),
              sum(r["delta"]>EPS for r in at),round(record["elapsed"],2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--tuned",action="store_true")
    args=cli.parse_args()
    run(args.root,args.family,args.seed,args.tuned)
