"""PIVOT. Matched linear vs nonlinear read of an immutable STAYSTITCH state."""
import sys,time,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import staystitch_fit as fixed
import pivot_cases as cases
from pivot_cases import c,pin,ARMS,FIRST,exam,course
from staystitch_fit import (torch,F,m,ready,read,save,sha,digest,pack,surface,
                            checkpoint,reload,B,MAX,N,STEPS)
from loom_counts import rows
from torch import nn
DECK="597c11369360131decfb6dc900838b34098957d053e221f0a2047200c6193f66"
ROOT="v2pivot28"


def code():
    return {**fixed.code(),**{t:sha(Path(__file__).with_name(t+".py"))
             for t in ("pivot_fit","pivot_cases","staystitch_cases")}}


def guard(h,t):
    assert time.monotonic()-t<=3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**30


def folder(h,i,a):
    assert i in (1,2,3)and a in ARMS
    p=h/ROOT/(a+str(i))
    assert p==p.resolve()and not any((v/".git").exists()for v in (p,*p.parents))
    return p


def parent(h,out,i):
    lex,pool,s=surface(h,out,i)
    cell,_,fit=fixed.load(h,i,"full",s)
    ref,=[r for r in rows("fits","staystitch")if r["seed"]==i and r["arm"]=="full"]
    assert fit["mark"]["hash"]==ref["final"] and digest(cell.state_dict())==ref["last"]
    assert s["surface"]==ref["surface"] and not any(p.requires_grad for p in cell.parameters())
    return cell,lex,pool,dict(**s,body=ref["last"],origin=ref["final"])


class Mix(nn.Module):
    def __init__(self,nonlinear):
        super().__init__()
        self.first=nn.Linear(32,32)
        self.last=nn.Linear(32,2)
        self.nonlinear=nonlinear
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
        assert sum(p.numel()for p in self.parameters())==1122

    def forward(self,z):
        u=self.first(z)
        return self.last(u.tanh()if self.nonlinear else u)


class Current(nn.Module):
    def __init__(self,base,add):
        super().__init__()
        self.base=base
        self.add=add

    def forward(self,z):return self.base(z)+self.add(z)


def init(i,arm):
    assert arm in ARMS
    torch.manual_seed(2847911+71*i)
    value=Mix(arm.endswith("_mix"))
    return value,torch.optim.Adam(value.parameters(),lr=.01,foreach=False)


@torch.no_grad()
def observed(cell,x,lex,pool):
    (ids,tags),receipt=pack(lex,x)
    first=tags.eq(1).long().argmax(1)<tags.eq(2).long().argmax(1)
    pos=tags.any(1)
    assert int(pos[FIRST:].sum())==1536 and int((first&pos)[FIRST:].sum())==768
    short=[]
    for row in ids.split(B):
        z=F.embedding(row,pool)
        present=row.ge(8)
        s,_,_,d=cell.controls(z,present,torch.zeros_like(present),cell.initial(len(row))[0],"split")
        out=s[:,-1].contiguous()
        assert torch.allclose(d[:,-1],cell.read(out).sigmoid(),atol=2.e-6,rtol=0.)
        short.append(out)
    live=torch.cat(short)
    old=cell.read(live)
    target=torch.stack((pos&first,pos&~first),1).float()
    target[:FIRST]=old[:FIRST].sigmoid()
    assert target[FIRST:].sum()==1536
    return (live,old,target),ids,receipt


def update(value,opt,raw,draw,j):
    x,old,target=[v[draw]for v in raw]
    opt.zero_grad(set_to_none=True)
    logits=old+value(x)
    if j==1:assert torch.equal(logits,old)
    loss=F.binary_cross_entropy_with_logits(logits,target)
    assert loss.isfinite()
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
    if j in (1,2):
        assert value.last.weight.grad.abs().sum()>0
        assert bool(value.first.weight.grad.abs().sum()>0)==(j==2)
    opt.step()
    return dict(j=j,loss=round(1.e8*float(loss.detach())),norm=round(1.e8*float(grad)),
          exact=int((logits.gt(0.)==target.gt(.5)).all(1).sum()),
          net=digest(value.state_dict()),adam=digest(opt.state_dict()))


def train(h,out,i,stage):
    start=time.monotonic()
    guard(h,start)
    cell,lex,pool,original=parent(h,out,i)
    batches=list(c.batches(i))
    assert len(batches)==STEPS and pin(exam())==DECK
    old_ids=None
    for mode in ("old","cross"):
        words=course(i,mode)
        raw,ids,stamp=observed(cell,words,lex,pool)
        assert not set(v[0]for v in words)&set(t[2]for t in exam())
        if mode=="old":old_ids=ids.clone()
        assert torch.equal(ids.sort(1).values,old_ids.sort(1).values)
        for arm in (mode+"_line",mode+"_mix"):
            t=time.monotonic()
            root=folder(h,i,arm)
            root.mkdir(exist_ok=True,parents=True)
            model,opt=init(i,arm)
            cfg=dict(seed=i,arm=arm,start=2847911+71*i,first=digest(model.state_dict()),rate=10000,
              input=original,course=pin(words),tape=stamp,observed=digest(raw),order=pin(batches),
              total=N,steps=STEPS,batch=B,examples=int((ids>=8).sum()),vocabulary=digest(ids.sort(1).values),
              deck=DECK,files=code(),version=str(torch.__version__))
            if stage=="check":
                z=ids[FIRST:FIRST+B]
                x=F.embedding(z,pool)
                prior=m.inspect(cell,x,z>=8,"split")
                old=cell.read
                try:
                    cell.read=Current(old,model)
                    now=m.inspect(cell,x,z>=8,"split")
                    assert all(torch.equal(u,v)for u,v in zip(prior,now,strict=True))
                finally:cell.read=old
                for j in (1,2,3):update(model,opt,raw,batches[j-1],j)
                assert digest(model.state_dict())!=cfg["first"]
                print("PIVOT",i,arm,"checked",cfg["examples"],flush=True)
                continue
            pre=stage=="pre"
            path=root/(stage+".json")
            if path.exists():
                data=read(path)
                assert data["cfg"]==cfg
                reload(root,cfg,data)
                continue
            if pre:series=[]
            else:
                prefix=read(root/"pre.json")
                x=reload(root,cfg,prefix)
                assert x["step"]==100 and len(prefix["history"])==110
                model.load_state_dict(x["net"])
                opt.load_state_dict(x["opt"])
                torch.set_rng_state(x["rng"])
                series=prefix["history"][:100]
            for j in range(len(series)+1,(110 if pre else STEPS)+1):
                stamp0=update(model,opt,raw,batches[j-1],j)
                if not pre and j<=110:assert stamp0==prefix["history"][j-1]
                series.append(stamp0)
                if j in (100,STEPS):mark=checkpoint(root,cfg,series,model,opt)
            assert digest(raw)==cfg["observed"]and digest(cell.state_dict())==original["body"]
            assert digest(pool)==original["surface"]
            save(path,dict(cfg=cfg,history=series,mark=mark,seconds=time.monotonic()-t,
                           cumulative=time.monotonic()-start))
            print("PIVOT",i,arm,stage,len(series),series[-1]["loss"],round(time.monotonic()-start,1),flush=True)
            guard(h,start)


def load(h,i,a,source):
    p=folder(h,i,a)
    x,y=[read(p/(part+".json"))for part in ("pre","fit")]
    cfg=y["cfg"]
    assert x["cfg"]==cfg and cfg["files"]==code()and cfg["input"]==source
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["deck"]==DECK
    assert pin(course(i,a.split("_")[0]))==cfg["course"]
    assert x["history"]==y["history"][:110]and len(y["history"])==STEPS
    assert reload(p,cfg,x)["step"]==100
    end=reload(p,cfg,y)
    assert end["step"]==STEPS
    add,_=init(i,a)
    assert digest(add.state_dict())==cfg["first"]
    add.load_state_dict(end["net"])
    return add.requires_grad_(False).eval(),x,y


if __name__=="__main__":
    ready()
    stage=sys.argv[3]
    assert stage in ("check","pre","fit")
    if stage=="check":cases.audit()
    for arg in sys.argv[4:]:train(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),stage)
