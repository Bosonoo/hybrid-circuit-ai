"""CROSSTOWN. Full writer on a fixed unseen-pair experiment. No external inputs at inference."""
from pathlib import Path
import hashlib, json, math, os, sys, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
import seafold_wire as w
import tramline_cases as c

ARMS = ("open", "fresh", "tail", "baretail", "nodecay", "matrix", "shuffle")
LR = .0003
END = 32000
PERIOD = 25


def piece(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def make_inputs(ids):
    letters = c.stations(ids)
    x = [c.pack(ids,k) for k in (0,1)]
    return dict(letters=letters, x=x, deck=c.DECK, alphabet=w.ALPHABET)


def create(path, seed, arm, device="cuda"):
    assert arm in ARMS and seed in (1,2,3)
    info = w.prepare(path,device)
    assert info["seed"]==seed and info["weights"]==w.PARENTS[seed-1]
    if arm in ("fresh","baretail"):
        torch.manual_seed(w.SEED+seed)
        net=w.Writer(w.Longview(w.Refrain("large",False,1),"fade",False),"open",False).to(device)
    else:
        net=w.build(path,info,device,False)
        assert w.flat(net)==w.PARENTS[seed-1]
    assert sum(v.numel() for v in net.parameters())==w.AMOUNT
    assert sum(x.numel() for block in net.initial(1) for x in block)==28197
    net.requires_grad_(True).train()
    if arm in ("tail","baretail"):
        net.requires_grad_(False)
        net.base.layers[-1].requires_grad_(True)
    return net


def settings(net,arm):
    group=[(k,v) for k,v in net.named_parameters() if v.requires_grad]
    decay=0. if arm=="nodecay" else 2.
    matrix=[v for k,v in group if v.ndim>1]
    slow=[v for k,v in group if v.ndim==1]
    assert len(matrix)+len(slow)==len(group)
    return [dict(params=matrix,weight_decay=decay),
            dict(params=slow,weight_decay=0. if arm=="matrix" else decay)]


def adam(net,arm):
    return torch.optim.AdamW(settings(net,arm),lr=LR,betas=(.9,.999),eps=1e-8,
                             fused=True,foreach=False)


def score(logits,truth):
    z=logits.double()
    assert torch.isfinite(z).all()
    top=z.topk(2,-1)
    ties=top.values[:,0]-top.values[:,1]<=1.e-6
    q=top.indices[:,0].masked_fill(ties,-1)
    lp=z.log_softmax(-1)
    val=lp.gather(1,truth[:,None])
    competitor=top.values.gather(1,top.indices[:,:1].eq(truth[:,None]).long())
    return dict(hits=int(q.eq(truth).sum()),ties=int(ties.sum()),prob=float(val.exp().mean()),
                entropy=float(-(lp.exp()*lp).sum(1).mean()),loss=float(-val.mean()),
                margin=float((z.gather(1,truth[:,None])-competitor).mean()),top=q.tolist(),
                hash=piece(logits))


class Course:
    def __init__(self,path,inputs,seed,arm):
        self.seed,self.arm=seed,arm
        self.net=create(path,seed,arm)
        self.initial=w.flat(self.net)
        self.part=[p for p in self.net.parameters() if p.requires_grad]
        self.count=sum(p.numel() for p in self.part)
        assert self.count==(4097280 if arm in ("tail","baretail") else w.AMOUNT)
        self.frozen=[(k,p)for k,p in self.net.named_parameters() if not p.requires_grad]
        self.fixed=self.untrained()
        self.inputs=inputs
        assert inputs["deck"]==c.DECK and inputs["alphabet"]==w.ALPHABET
        self.x=[torch.tensor(v,device="cuda") for v in inputs["x"]]
        assert [tuple(v.shape) for v in self.x]==[(300,10),(115,10)]
        table=torch.tensor(inputs["letters"],device="cuda")
        assert len(set(inputs["letters"]))==23
        keys=c.labels("shuffled" if arm=="shuffle" else "decay")
        self.y=[table[torch.tensor(k,device="cuda")] for k in keys[:2]]
        self.gold=torch.stack((self.y[0],torch.full_like(self.y[0],3)),1)
        self.lesson=torch.cat((self.x[0],self.gold[:,:1]),1)
        self.opt=adam(self.net,arm)

    def untrained(self):
        return w.stamp([(k,piece(p))for k,p in self.frozen])

    def forward(self,inp):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return self.net(inp)[0].float()

    def gradients(self):
        z=self.forward(self.lesson)[:,-2:]
        cost=F.cross_entropy(z.reshape(-1,4096),self.gold.flatten())
        cost.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.part,1.,foreach=False,error_if_nonfinite=False)
        v=z[:,0].detach()
        y=v.gather(1,self.gold[:,:1])
        hit=(((y-v).abs()<=1.e-6).sum(-1)==1)&(y[:,0]==v.max(-1).values)
        return torch.stack((cost.detach(),norm.detach(),hit.sum().float()))

    @torch.no_grad()
    def measure(self,j):
        res=dict(step=j)
        for key,inp,y in zip(("practice","monitor"),self.x,self.y,strict=True):
            out=score(self.forward(inp)[:,-1],y)
            res[key]=out.pop("hits")
            res.update({key+"_"+k:v for k,v in out.items()})
        return res

    @torch.no_grad()
    def causal(self):
        z=self.forward(self.lesson)
        v=self.lesson.clone()
        v[:,-1]=torch.roll(v[:,-1],1)
        alt=self.forward(v)
        assert torch.equal(z[:,:-1],alt[:,:-1]) and not torch.equal(z[:,-1],alt[:,-1])
        plain=self.forward(self.x[0])[:,-1]
        return dict(logits=piece(z),alt=piece(alt),prefix_gap=float((z[:,-2]-plain).abs().max()),
                    disagreement=int((z[:,-2].argmax(-1)!=plain.argmax(-1)).sum()))

    def audit(self):
        self.net.zero_grad(set_to_none=True)
        result=self.gradients().cpu().tolist()
        d={}
        for k,v in self.net.named_parameters():
            if not v.requires_grad:
                assert v.grad is None
                continue
            assert v.grad is not None,k
            d[k]=dict(n=v.numel(),norm=float(v.grad.norm()),nz=int(torch.count_nonzero(v.grad)),
                      digest=piece(v.grad))
        assert all(math.isfinite(r["norm"]) for r in d.values())
        assert len([z for z in d.values() if z["norm"]>0])>0
        self.net.zero_grad(set_to_none=True)
        return dict(stats=result,grad=d)

    def compile(self):
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.net.zero_grad(set_to_none=True)
                self.gradients()
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()
        self.net.zero_grad(set_to_none=True)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=self.stream):
            self.stats=self.gradients()
        self.refs=[p.grad for p in self.part]
        assert all(v is not None for v in self.refs)
        self.graph.replay()
        torch.cuda.synchronize()

    def step(self):
        self.graph.replay()
        assert all(p.grad is v for p,v in zip(self.part,self.refs,strict=True))
        self.opt.step()
        return self.stats

    def check_graph(self,exam):
        assert self.stats.cpu().tolist()==exam["stats"]
        for k,p in self.net.named_parameters():
            if p.requires_grad:assert piece(p.grad)==exam["grad"][k]["digest"],k
        assert self.initial==w.flat(self.net)
        return True
