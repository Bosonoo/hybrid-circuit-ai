"""Unaided generation on anonymous token inputs. No decoding, targets or naming rules here."""
from pathlib import Path
import sys
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import time
from hashlib import sha256
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_wire as w

N=12
WIDTH=4096
RANGE=tuple((f,d,g)for f in w.HOLD for d in range(4) for g in range(2))
EXAM=RANGE+(("retained",0,0),("retained",0,1))


def freeze(x):
    return sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()


def pack(state):
    return torch.cat([t for part in state for t in part],dim=1)


class Clock:
    def __init__(self,net,device):
        self.net=net.eval()
        self.init=net.initial(N)
        self.layout=[tuple(t.size(1) for t in b)for b in self.init]
        self.buf=pack(self.init)
        self.x=torch.zeros((N,1),dtype=torch.long,device=device)
        self.ticks=0
        self.graph=None
        if device=="cuda":
            s=torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    self.step()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.result=self.step()
        self.buf.zero_()
        # Compare graph with the direct, single-tick call including every state.
        for k in range(18):
            self.x[:,0]=(torch.arange(N,device=device)+k*61+15)%4096 if k>=2 else k
            expected=self.step()
            value=self.one()
            assert torch.isfinite(value).all() and torch.equal(value,expected)
            self.buf.copy_(value[:,WIDTH:])
        self.proof=freeze(self.buf)

    def step(self):
        start=0
        values=[]
        for group in self.layout:
            row=[]
            for n in group:
                row.append(self.buf[:,start:start+n].contiguous())
                start+=n
            values.append(tuple(row))
        assert start==self.buf.size(1)
        out,tail=self.net(self.x,tuple(values))
        return torch.cat((out[:,0],pack(tail)),dim=1)

    def one(self):
        if self.graph is None:
            return self.step()
        self.graph.replay()
        return self.result

    def advance(self,lists,state=None):
        n=max(map(len,lists))
        x=torch.tensor([[0]*(n-len(p))+p for p in lists],device=self.x.device)
        assert x.shape==(N,n) and x.min()>=0 and x.max()<WIDTH and n>0
        skip=state is not None
        self.buf.copy_(state if skip else pack(self.init))
        for t in x.unbind(1):
            self.x[:,0].copy_(t)
            data=self.one()
            tail=data[:,WIDTH:]
            self.buf.copy_(torch.where(t[:,None]!=0,tail,self.buf)if skip else tail)
            self.ticks+=1
        return data[:,:WIDTH].cpu().clone(),self.buf.clone()


def answer(clock,mask,lines,state,rand=None):
    prob,state=clock.advance(lines,state)
    start=freeze(state)
    ids=[]
    bads=[]
    alive=torch.ones(N,dtype=torch.bool)
    for j in range(12 if rand is None else len(rand)):
        if not alive.any():
            break
        p=prob.masked_fill(~mask,-torch.inf)
        if rand is None:
            chosen=p.argmax(-1)
        else:
            cdf=(p.double()/.8).softmax(-1).cumsum(-1)
            chosen=(cdf<=rand[j,:,None]).long().sum(-1)
        assert torch.isfinite(prob).all() and mask[chosen].all()
        ids.append(torch.where(alive,chosen,-1))
        bads.append(alive&~mask[prob.argmax(-1)])
        clock.x[:,0].copy_(chosen)
        nxt=clock.one()
        following=nxt[:,WIDTH:]
        state=torch.where(alive[:,None].to(following.device),following,state)
        clock.buf.copy_(state)
        prob=nxt[:,:WIDTH].cpu().clone()
        clock.ticks+=1
        alive=alive & chosen.ne(3)
    return dict(start=start,end=freeze(state),ids=torch.stack(ids,1).tolist(),
                bad=torch.stack(bads,1).sum(1).tolist()),state


def examine(clock,mask,exam,index,rolls,timing):
    f,d,g=index
    n=g*N
    keep=lambda seq:seq[n:n+N]
    if f=="retained":
        return {str(k):answer(clock,mask,keep(lines),None)[0] for k,lines in enumerate(exam[f])}
    q=exam[f][d]
    _,account=clock.advance(keep(q["context"]))
    code=freeze(account)
    receipt={}
    if timing:
        receipt["job"],_=answer(clock,mask,keep(q["job"]),account)
        receipt["sample"],_=answer(clock,mask,keep(q["story"]),account,rolls[:16,:N])
    else:
        for name in ("story","job","tool","effect"):
            receipt[name],tail=answer(clock,mask,keep(q[name]),account,rolls[:,n:n+N] if name=="story" else None)
            if name=="story":
                ended=tail
            assert freeze(account)==code
        ask=[q["name"]]*N
        receipt["instant"],_=answer(clock,mask,ask,ended)
        receipt["interruption"],later=answer(clock,mask,[q["aside"]]*N,ended)
        receipt["delayed"],_=answer(clock,mask,ask,later)
        receipt["reset"],_=answer(clock,mask,[[0]+x for x in ask],None)
    assert freeze(account)==code
    return dict(account=code,**receipt)


def part(index):
    return "%s_%d_%d.json"%index


@torch.no_grad()
def run(root,device,v,phase,kind):
    assert phase in ("exam","replay") and kind in ("timing","course")
    assert v in ("frozen",*w.COURSES)
    if device=="cuda" and sys.platform=="win32":
        raise ValueError("use original local study")
    start=time.monotonic()
    w.disk(root)
    info=w.prepare(root,device)
    timing=kind=="timing"
    assert timing or info["weights"]!="random"
    net=w.build(root,info,device,False).requires_grad_(False)
    stage=root/(kind+"_"+v)
    initial=w.flat(net)
    if v!="frozen":
        record=w.read(stage/"fit.json")
        before=w.read(stage/"pre.json")
        assert record["witness"]==before["witness"] and record["updates"][:10]==before["updates"][-10:]
        assert record["saved"]==(11 if timing else w.STEPS)
        assert record["method"]["parent"]==initial and record["method"]["input"]==w.digest(root/"manifest.json")
        w.load_flat(stage/"editable.f32",w.select(net),w.CHANGE,record["trained"])
        assert w.flat(net,w.select(net))==record["method"]["immutable"]
    elif phase=="exam":
        stage.mkdir(exist_ok=False)
    loaded=w.flat(net)
    inputs=w.read(root/"queries.json")
    mask=torch.tensor(inputs["legal"],dtype=torch.bool)
    assert mask.shape==(4096,) and mask.nonzero()[0].item()==3 and not mask[4:8].any()
    a=inputs["noise"]
    rolls=torch.tensor(a,dtype=torch.float64)
    assert rolls.shape==(192,24) and rolls.min()>=0 and rolls.max()<1.
    clock=Clock(net,device)
    ready=time.monotonic()
    records={}
    deck=EXAM[:1]if timing else EXAM
    for idx in reversed(deck)if phase=="replay" else deck:
        w.disk(root)
        name=part(idx)
        now=time.monotonic()
        data=examine(clock,mask,inputs,idx,rolls,timing)
        dest=stage/name
        if phase=="replay":
            assert data==w.read(dest)
        else:
            w.write(dest,data)
        records[name]=w.digest(dest)
        print(kind,v,phase,name,clock.ticks,round(time.monotonic()-now,3),flush=True)
    assert w.flat(net)==loaded
    check=dict(scheme=w.digest(root/"manifest.json"),start=initial,final=loaded,clock=clock.proof,
               steps=clock.ticks,fields=clock.buf.size(1),results=records)
    if phase=="replay":
        assert check==w.read(stage/"exam.json")["proof"]
    w.write(stage/(phase+".json"),dict(proof=check,setup=ready-start,wall=time.monotonic()-start))


if __name__=="__main__":
    run(Path(sys.argv[1]),*sys.argv[2:])
