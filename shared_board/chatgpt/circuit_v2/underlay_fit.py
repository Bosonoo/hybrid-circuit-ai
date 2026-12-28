"""UNDERLAY. Calibrate addresses with the frozen Quick learner and original course."""
import sys,time,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hasp_cases as cases
import fullspan_run as fp
from fullspan_fit import torch,F,B,m,N,STEPS,pack,pin,read,save,checkpoint,reload,digest,sha,ready
from fullspan_run import DECK
from buckle_cell import Current,Pulse
from wicket_cases import FIRST,exam,course
from pivot_counts import strict
from twinlamp_run import tell

ROOT="v2underlay28"
DEPOSITS=("full","store")
MODES=("order","supported")
ARMS=tuple(b+"_"+a for b in DEPOSITS for a in MODES)


class Return(torch.nn.Module):
    def __init__(self,saved,shift):
        super().__init__()
        self.saved=saved
        self.shift=shift

    def initial(self,n):
        return torch.cat((self.saved.initial(n),self.shift.initial(n)),1)

    def forward(self,x,heard,previous,clear):
        v,q=self.saved(x,heard,previous[:,:9].contiguous(),clear)
        b,s=self.shift(x,heard,previous[:,9:].contiguous(),clear)
        return v+b,torch.cat((q,s),-1)


def code():
    return {**fp.code(),"underlay_fit":sha(Path(__file__))}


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
    assert digest(add.state_dict())==p["extra"]==proofs["store"]["extra"]
    return lex,pool,profile,base,add,proofs


@torch.no_grad()
def lessons(cell,addon,pool,ids,tags):
    values=[]
    for x,y in zip(ids.split(B),tags.split(B),strict=True):
        u=F.embedding(x,pool)
        heard=x.ge(8)
        clear=torch.zeros_like(heard)
        sh,g,r,_=cell.controls(u,heard,clear,cell.initial(B)[0],"split")
        correction,_=addon(u,heard,addon.initial(B),clear)
        logits=cell.read(sh)+correction
        w=m.expanded(g,r)
        def viable(a):
            test=tell(w[:,:,a],y,1)
            return torch.tensor([strict(dict(panel="early",**{k:v[j]for k,v in test.items()}))for j in range(B)])
        values.append((logits[:,-1].contiguous(),torch.stack((viable(0),viable(1)),1).bool()))
    output,can=map(torch.cat,zip(*values,strict=True))
    positive=tags.eq(1).any(1)
    location=(tags.eq(1).long().argmax(1)<tags.eq(2).long().argmax(1)) | ~tags.eq(2).any(1)
    left=torch.stack((positive&location,positive&~location),1)
    early=torch.arange(len(ids))<FIRST
    correct=(left&can).any(1)
    reverse=early&positive&~correct&can.any(1)
    skip=early&positive&~can.any(1)
    assert int(positive[:FIRST].sum())==3776 and int(positive[FIRST:].sum())==1536
    assert not (reverse&skip).any()
    direct=torch.where(early[:,None],left.float(),output.sigmoid())
    target=torch.where(reverse[:,None],direct.flip(1),direct)
    target=torch.where(skip[:,None],output.sigmoid(),target)
    assert (target[reverse]==can[reverse]).all()
    assert torch.equal(target[FIRST:],direct[FIRST:])
    assert (target[early&~positive]==0.).all()
    counts=dict(switched=int(reverse.sum()),kept=int(skip.sum()),agreed=int((early&correct).sum()))
    assert sum(counts.values())==3776
    return output,{"order":direct,"supported":target},counts


def init(i,a):
    assert a in ARMS
    torch.manual_seed(2851077+71*i)
    value=Pulse("bind")
    assert sum(p.numel()for p in value.parameters())==1042
    return value,torch.optim.Adam(value.parameters(),lr=.01,foreach=False)


def update(value,opt,raw,draw,j,pool):
    ids,previous,teaching=[t[draw]for t in raw]
    opt.zero_grad(set_to_none=True)
    residual,_=value(F.embedding(ids,pool),ids>=8)
    logits=previous+residual[:,-1]
    if j==1:assert torch.equal(logits,previous)
    loss=F.binary_cross_entropy_with_logits(logits,teaching)
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
    if j in (1,2):
        assert value.last.weight.grad.abs().sum()>0
        assert bool(value.first.weight.grad.abs().sum()>0)==(j==2)
    opt.step()
    return dict(j=j,loss=round(1.e8*float(loss.detach())),norm=round(1.e8*float(norm)),
        pieces=int((ids>=8).sum()),sharp=int(((teaching==1.)|(teaching==0.)).all(1).sum()),
        agreement=int((logits.gt(0.)==teaching.gt(.5)).all(1).sum()),
        net=digest(value.state_dict()),adam=digest(opt.state_dict()))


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
        old,teaching,diagnostic=lessons(cell,add,pool,ids,tags)
        for name in MODES:
            arm=mode+"_"+name
            raw=ids,old,teaching[name]
            t=time.monotonic()
            root=folder(h,i,arm)
            root.mkdir(exist_ok=True,parents=True)
            model,opt=init(i,arm)
            cfg=dict(seed=i,arm=arm,start=2851077+71*i,first=digest(model.state_dict()),rate=10000,
              input=identity,course=pin(words),tape=stamp,observed=digest(raw),order=pin(batches),
              total=N,steps=STEPS,batch=B,examples=int((ids>=8).sum()),targets=digest(teaching[name]),
              deck=DECK,files=code(),version=str(torch.__version__),**diagnostic)
            if stage=="check":
                z=ids[FIRST:FIRST+B]
                x=F.embedding(z,pool)
                prior=m.inspect(Current(cell,add),x,z>=8,"split")
                now=m.inspect(Current(cell,Return(add,model)),x,z>=8,"split")
                assert all(torch.equal(u,v)for u,v in zip(prior,now,strict=True))
                assert torch.allclose(prior[-1],old[FIRST:FIRST+B].sigmoid(),atol=2.e-6,rtol=0.)
                for j in (1,2,3):update(model,opt,raw,batches[j-1],j,pool)
                assert digest(model.state_dict())!=cfg["first"]
                print("UNDERLAY",i,arm,"checked",diagnostic,flush=True)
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
                stamp0=update(model,opt,raw,batches[j-1],j,pool)
                if not pre and j<=110:assert stamp0==prefix["history"][j-1]
                series.append(stamp0)
                if j in (100,STEPS):mark=checkpoint(root,cfg,series,model,opt)
            assert digest(raw)==cfg["observed"]and digest(cell.state_dict())==identity["storage"]
            assert digest(pool)==profile["surface"]
            save(path,dict(cfg=cfg,history=series,mark=mark,seconds=time.monotonic()-t,
                           cumulative=time.monotonic()-start))
            print("UNDERLAY",i,arm,stage,len(series),series[-1]["loss"],round(time.monotonic()-start,1),flush=True)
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
