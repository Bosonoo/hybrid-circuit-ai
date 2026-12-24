"""TRAMLINE. Cache only invariant currents in the frozen OPEN writer.
No cache is used for free answers or in the other studies.
"""
import sys,math,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worldschool_train as t
from worldschool_train import torch,w,F
from book_cell import norm,Contacts
import tramline_cases as c
from bluelift_run import Cooling

CELLS=4097280
LIMIT=13*2**29
SECONDS=6000
RATE=.0003


def sha(x):
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def mode():
    return torch.autocast("cuda",dtype=torch.bfloat16)


def load(home,seed):
    net,_,_=t.base(home,seed)
    net.requires_grad_(False).eval()
    part=net.base.layers[-1].requires_grad_(True)
    assert len(net.base.layers)==12 and not net.base.silent and isinstance(part,Contacts)
    assert w.flat(net)==w.PARENTS[seed-1]and sum(p.numel()for p in part.parameters())==CELLS
    assert sum(v.numel()for g in net.initial(1)for v in g)==28197
    t.fast.enable()
    return net,part


def optimizer(part,a):
    return torch.optim.AdamW(part.parameters(),lr=RATE,weight_decay=0. if a=="plain"else 2.,foreach=False)


@torch.no_grad()
def currents(net,x):
    """The last layer sees unaltered input and returns zero during collection.
    Norm of zero is zero. At intensity this gives just the frozen echo summand.
    """
    z={}
    def last(layer,inputs,result):
        z["args"]=inputs
        return torch.zeros_like(result[0]),result[1]
    def brightness(m,inputs):
        z["light"]=inputs[0]
    def echo(m,inputs):
        z["extra"]=inputs[0]
    hooks=(net.base.layers[-1].register_forward_hook(last),
           net.base.spread.register_forward_pre_hook(brightness),
           net.base.intensity.register_forward_pre_hook(echo))
    try:
        with mode():
            net(x)
    finally:
        for k in hooks:k.remove()
    assert z["args"][0].shape==z["extra"].shape==(*x.shape,640)
    assert torch.equal(z["args"][-1],x.eq(0).unsqueeze(-1))
    return z


class Batch:
    def __init__(self,net,x):
        self.net=net
        self.x=x
        self.frozen=currents(net,x)

    def replay(self):
        bank=self.frozen
        core=self.net.base
        light=bank["light"]
        x,_=core.layers[-1](*bank["args"])
        v=norm(x)+bank["extra"]
        same,twin=torch.tanh(core.intensity(v).float()).chunk(2,-1)
        direct=F.linear(v,core.embedding.weight)
        mixed=torch.cat((same*light,twin*light),-1)
        delta=F.linear(mixed,core.both)*(18./core.echo_width)
        return direct+delta

    def forward(self,full):
        with mode():
            if full:return self.net(self.x)[0]
            return self.replay()


def score(a,y):
    z=a.double()
    assert torch.isfinite(z).all()
    v,p=z.max(-1)
    ties=((v[:,None]-z)<=1.e-6).sum(-1)>1
    choice=torch.where(ties,torch.full_like(p,-1),p)
    lp=z.log_softmax(-1)
    corr=lp.gather(1,y[:,None])
    return dict(n=int(y.numel()),hits=int(choice.eq(y).sum()),ties=int(ties.sum()),
                prob=float(corr.exp().mean()),entropy=float(-(lp.exp()*lp).sum(1).mean()),
                loss=float(-corr.mean()),hash=sha(a),top=choice.tolist())


def tick(out,gold,part):
    z=out[:,-2:].float()
    risk=F.cross_entropy(z.reshape(-1,4096),gold.flatten())
    risk.backward()
    size=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,foreach=False,error_if_nonfinite=False)
    v=z[:,0].detach()
    target=v.gather(1,gold[:,:1])
    hit=(((target-v).abs()<=1.e-6).sum(-1)==1)&(target[:,0]==v.max(-1).values)
    return torch.stack((risk.detach(),size.detach(),hit.sum().float()))


class Graph:
    def __init__(self,pair,gold,part):
        self.part=part
        self.pair=pair
        self.gold=gold
        self.stream=torch.cuda.Stream()
        self.graph=torch.cuda.CUDAGraph()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                part.zero_grad(set_to_none=True)
                tick(pair.forward(False),gold,part)
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()
        part.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph,stream=self.stream):
            self.stats=tick(pair.forward(False),gold,part)
        self.grads=[p.grad for p in part.parameters()]
        assert all(v is not None for v in self.grads)

    def step(self,opt):
        self.graph.replay()
        for p,v in zip(self.part.parameters(),self.grads,strict=True):
            if p.grad is not v:p.grad=v
        risk,size,hits=self.stats.cpu().tolist()
        assert math.isfinite(risk)and math.isfinite(size)and 0<=hits<=300
        opt.step()
        return risk,size,int(hits)


class Course:
    def __init__(self,home,seed,arm):
        assert arm in c.ARMS
        self.arm=arm
        self.seed=seed
        self.net,self.part=load(home,seed)
        self.rest=w.flat(self.net,self.part)
        ids=t.b.encoder(home)
        self.letters=c.stations(ids)
        key=c.labels(arm)
        bank=torch.tensor(self.letters,device="cuda")
        self.y=[bank[torch.tensor(k,device="cuda")]for k in key[:2]]
        self.gold=torch.stack((self.y[0],torch.full_like(self.y[0],3)),1)
        self.questions=[Batch(self.net,torch.tensor(c.pack(ids,k),device="cuda"))for k in range(2)]
        self.practice=Batch(self.net,torch.cat((self.questions[0].x,self.gold[:,:1]),1))
        self.unique=[len(set(sha(v)for v in b.frozen["args"][0]))for b in self.questions]
        assert self.unique==[300,115]
        self.graph=Graph(self.practice,self.gold,self.part)
        self.opt=optimizer(self.part,arm)

    @torch.no_grad()
    def measure(self,j,full=False):
        res=dict(step=j)
        for name,b,y in zip(("practice","monitor"),self.questions,self.y,strict=True):
            raw=b.forward(full)[:,-1].float()
            if full:assert torch.equal(raw,b.forward(False)[:,-1].float())
            d=score(raw,y)
            res[name]=d.pop("hits")
            res.update({name+"_"+k:v for k,v in d.items()})
        return res

    def verify(self):
        """Disposable first update. Restore the exact initial state on exit."""
        initial=w.flat(self.part)
        keep={k:v.clone()for k,v in self.part.state_dict().items()}
        base=self.practice
        with torch.no_grad():
            z=base.forward(True)
            assert torch.equal(z,base.forward(False))
            swap=base.x.clone()
            swap[:,-1]=torch.where(swap[:,-1]==40,41,40)
            with mode():altered=self.net(swap)[0]
            assert torch.equal(z[:,:-1],altered[:,:-1])
            assert not torch.equal(z[:,-1],altered[:,-1])
            # Question-only batch is what the curve uses. The same prefix in
            # the full training sequence has the same meaning but may use a
            # different GEMM shape. Report the actual disagreement.
            plain=self.questions[0].forward(True)[:,-1].float()
            err=(plain-z[:,-2].float()).abs()
            disagree=int((plain.argmax(-1)!=z[:,-2].argmax(-1)).sum())
        self.part.zero_grad(set_to_none=True)
        expected=tick(base.forward(True),self.gold,self.part)
        grads=[p.grad.clone()for p in self.part.parameters()]
        assert all(torch.isfinite(x).all()for x in grads)
        assert all(p.grad is None for p in self.net.parameters()if not p.requires_grad)
        opt=optimizer(self.part,self.arm)
        opt.step()
        ref=t.proof(self.part,opt,())
        self.part.load_state_dict(keep)
        opt=optimizer(self.part,self.arm)
        self.graph.step(opt)
        assert torch.equal(self.graph.stats,expected)
        assert all(torch.equal(u,v)for u,v in zip(grads,self.graph.grads,strict=True))
        assert ref==t.proof(self.part,opt,())and w.flat(self.part)!=initial
        self.part.load_state_dict(keep)
        self.part.zero_grad(set_to_none=True)
        assert w.flat(self.part)==initial and w.flat(self.net,self.part)==self.rest
        self.measure(0,True)
        return dict(full=sha(z),gradient=c.c.seal([sha(k)for k in grads]),next=ref,
                    alternative=sha(altered),prefix_gap=float(err.max()),disagree=disagree,distinct=self.unique)
