"""SIEVE. A causal learned decision on what to let into two frozen sums."""
import sys,time,shutil,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hasp_cases as cases
import fullspan_run as fp
from fullspan_fit import torch,F,B,m,N,STEPS,pack,pin,read,save,checkpoint,reload,digest,sha,ready
from fullspan_run import DECK
from buckle_cell import Current
from wicket_cases import FIRST,exam,course

ROOT="v2sieve28"
DEPOSITS=("full","together")
MODES=("context","lexical","shuffled")
ARMS=tuple(b+"_"+a for b in DEPOSITS for a in MODES)


VARIANTS=("enter","hold","both","lexical","shuffled")
TESTS=tuple(k+"_"+v for k in DEPOSITS for v in VARIANTS)


def address(a):
    assert a in TESTS
    base,version=a.split("_")
    return base+"_"+(version if version in MODES else "context")


def features(x,short,version):
    return torch.cat((x,x[:,:,:32]if version=="lexical"else short),-1)


class Select(Current):
    def __init__(self,cell,read,switch,version):
        super().__init__(cell,read)
        self.switch=switch
        assert version in VARIANTS
        self.version=version

    def controls(self,x,heard,clear,previous,mode,fast=False):
        z,g,r,d=super().controls(x,heard,clear,previous,mode,fast)
        raw=self.switch(features(x,z[:,:,:32],self.version))
        q=(2*raw.sigmoid()).clamp_max(1.)
        if self.version!="hold":g=g*q
        if self.version!="enter":r=r+(1.-r)*(1.-q)
        r=torch.where(heard.unsqueeze(-1),r,1.).masked_fill(clear.unsqueeze(-1),0.)
        return z,g,r,d


def code():
    return {**fp.code(),"sieve_fit":sha(Path(__file__))}


@torch.no_grad()
def source(h,out,i):
    lex,pool,profile=fp.fit.surface(h,out,i)
    base={}
    proofs={}
    for key in DEPOSITS:
        cell,_,fitted=(fp.first if key=="full"else fp.fit).load(h,i,key,profile)
        base[key]=cell
        ref=[read(fp.packet(h,i,key+"_quick",phase))for phase in ("exam","repeat")]
        z=ref[0]["proof"]
        assert z==ref[1]["proof"]and pin(z)==ref[1]["stamp"]==ref[0]["stamp"]
        assert z["read"]==fitted["mark"]["hash"]and z["course"]==pin(fitted["cfg"])
        assert z["scripts"]==fp.code()and z["deck"]==DECK
        assert digest(cell.state_dict())==fitted["history"][-1]["net"]
        proofs[key]=dict(**profile,storage=digest(cell.state_dict()),parent=pin(z),origin=z["read"],extra=z["reader"])
    p=proofs["full"]
    add,_,_=fp.prior.restore(h,i,"quick_true",dict(**profile,body=p["storage"],origin=p["origin"]))
    assert digest(add.state_dict())==p["extra"]==proofs["together"]["extra"]
    return lex,pool,profile,base,add,proofs


@torch.no_grad()
def lessons(i,cell,pool,ids,tags):
    values=[]
    for row in ids.split(B):
        x=F.embedding(row,pool)
        heard=row.ge(8)
        details=cell.controls(x,heard,torch.zeros_like(heard),cell.initial(B)[0],"split")
        values.append(details[0])
    short=torch.cat(values).detach()
    actual=(tags>0).float()
    mixed=actual.clone()
    rng=random.Random(2851721+31*i)
    for k,n in enumerate((ids>=8).sum(1).tolist()):
        assert n and bool((ids[k,:n]>=8).all())
        index=rng.sample(range(n),n)
        mixed[k,:n]=actual[k,index]
    assert not torch.equal(actual,mixed)and torch.equal(actual.sum(1),mixed.sum(1))
    assert not (actual*(ids<8)).any()
    assert short.shape==ids.shape+(32,)
    return short,dict(context=actual,lexical=actual,shuffled=mixed),dict(
          positive=int(actual.sum()),moved=int((mixed!=actual).sum()),states=digest(short))


def init(i,a):
    assert a in ARMS
    torch.manual_seed(2851721+31*i)
    value=torch.nn.Linear(160,1)
    with torch.no_grad():
        value.weight.zero_()
        value.bias.zero_()
    return value,torch.optim.Adam(value.parameters(),lr=.01,foreach=False)


def update(value,opt,raw,draw,j,pool,version):
    ids,short,teach=[t[draw]for t in raw]
    opt.zero_grad(set_to_none=True)
    visible=ids.ge(8)
    logits=value(features(F.embedding(ids,pool),short,version)).squeeze(-1)
    loss=F.binary_cross_entropy_with_logits(logits[visible],teach[visible])
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
    if j==1:
        assert value.weight.grad.abs().sum()>0 and not logits.ne(0.).any()
    opt.step()
    on=logits.ge(0.)&visible
    return dict(j=j,loss=round(1.e8*float(loss.detach())),norm=round(1.e8*float(norm)),
        pieces=int(visible.sum()),positive=int(teach.sum()),kept=int((on&teach.bool()).sum()),
        extra=int((on&~teach.bool()).sum()),net=digest(value.state_dict()),adam=digest(opt.state_dict()))


def guard(h,t):
    assert time.monotonic()-t<=3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**30


def folder(h,i,a):
    assert i in (1,2,3)and a in ARMS
    p=h/ROOT/(a+str(i))
    assert p==p.resolve()and not any((v/".git").exists()for v in (p,*p.parents))
    return p


def train(h,out,i,stage):
    start=time.monotonic()
    guard(h,start)
    lex,pool,profile,bank,add,receipts=source(h,out,i)
    batches=list(cases.batches(i))
    assert len(batches)==STEPS and pin(exam())==DECK
    words=course(i,"weave")
    assert not set(v[0]for v in words)&set(t[2]for t in exam())
    (ids,tags),stamp=pack(lex,words)
    for mode in DEPOSITS:
        cell=bank[mode]
        identity=receipts[mode]
        states,teaching,diagnostic=lessons(i,cell,pool,ids,tags)
        for name in MODES:
            arm=mode+"_"+name
            raw=ids,states,teaching[name]
            t=time.monotonic()
            root=folder(h,i,arm)
            root.mkdir(exist_ok=True,parents=True)
            model,opt=init(i,arm)
            cfg=dict(seed=i,arm=arm,start=2851721+31*i,first=digest(model.state_dict()),rate=10000,
              input=identity,course=pin(words),tape=stamp,observed=digest(raw),order=pin(batches),
              total=N,steps=STEPS,batch=B,examples=int((ids>=8).sum()),targets=digest(teaching[name]),
              deck=DECK,files=code(),version=str(torch.__version__),**diagnostic)
            if stage=="check":
                z=ids[FIRST:FIRST+B]
                x=F.embedding(z,pool)
                prior=m.inspect(Current(cell,add),x,z>=8,"split")
                now=m.inspect(Select(cell,add,model,"both"if name=="context"else name),x,z>=8,"split")
                assert all(torch.equal(u,v)for u,v in zip(prior,now,strict=True))
                for j in (1,2,3):update(model,opt,raw,batches[j-1],j,pool,name)
                assert digest(model.state_dict())!=cfg["first"]
                print("SIEVE",i,arm,"checked",diagnostic,flush=True)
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
                stamp0=update(model,opt,raw,batches[j-1],j,pool,name)
                if not pre and j<=110:assert stamp0==prefix["history"][j-1]
                series.append(stamp0)
                if j in (100,STEPS):mark=checkpoint(root,cfg,series,model,opt)
            assert digest(raw)==cfg["observed"]and digest(cell.state_dict())==identity["storage"]
            assert digest(pool)==profile["surface"]
            save(path,dict(cfg=cfg,history=series,mark=mark,seconds=time.monotonic()-t,
                           cumulative=time.monotonic()-start))
            print("SIEVE",i,arm,stage,len(series),series[-1]["loss"],round(time.monotonic()-start,1),flush=True)
            guard(h,start)


def load(h,i,a,source):
    p=folder(h,i,a)
    x,y=[read(p/(part+".json"))for part in ("pre","fit")]
    cfg=y["cfg"]
    assert x["cfg"]==cfg and cfg["files"]==code()and cfg["input"]==source
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["deck"]==DECK
    assert pin(course(i,"weave"))==cfg["course"]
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
