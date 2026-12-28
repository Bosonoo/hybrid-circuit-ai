"""JOINERY. Calibrate only the two existing retention rows. No change to the inference graph."""
import sys,time,shutil,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joinery_cases import ARMS,batches,course,rewrite,exam,audit,FIRST
from fullspan_fit import torch,F,m,B,N,STEPS,pack,pin,read,save,checkpoint,reload,digest,sha,ready
import fullspan_run as fp
from fullspan_run import DECK
from buckle_cell import Current

ROOT="v2joinery28"


def code():
    return {**fp.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
            ("joinery_fit","joinery_cases","vignette_cases","hasp_cases","wicket_cases")}}


@torch.no_grad()
def source(h,out,i):
    lex,pool,profile=fp.fit.surface(h,out,i)
    base={}
    proofs={}
    for key in ("full",):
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
    assert digest(add.state_dict())==p["extra"]
    return lex,pool,profile,base['full'],add,p


@torch.no_grad()
def hidden(model,pool,idx):
    short=[]
    for ids in idx.split(B):
        heard=ids>=8
        x=F.embedding(ids,pool)
        short.append(model.controls(x,heard,torch.zeros_like(heard),model.initial(B)[0],"split")[0])
    return torch.cat(short)


@torch.no_grad()
def lessons(i,arm,lex,bank,pool,ids,original):
    q=rewrite(i,arm)
    (edited,_),stamp=pack(lex,q)
    changed=edited!=ids
    valid=changed.any(1)
    assert int(changed.sum())==int(valid.sum())==1536 and not valid[:FIRST].any()
    assert (ids[changed]==lex.ids(".")[0]).all()and(edited[changed]==lex.ids(",")[0]).all()
    assert (ids>=8).equal(edited>=8)
    positions=changed.long().argmax(1)
    take=torch.arange(N)
    def single(inputs,z):
        return torch.cat((F.embedding(inputs[take,positions],pool),z[take,positions]),-1)
    teacher=single(ids,original)
    altered=single(edited,hidden(bank,pool,edited))
    initial=bank.control.weight[2:].detach()
    anchor=F.linear(teacher,initial,bank.control.bias[2:].detach())
    baseline=F.linear(altered,initial,bank.control.bias[2:].detach())
    gap=anchor-baseline
    assert not gap[~valid].any()
    return (ids,original,altered,gap,valid),dict(questions=pin(q),edited=stamp,
           matched=int(valid.sum()),locations=digest(positions),contacts=digest(teacher))


def init(i,a):
    assert a in ARMS
    torch.manual_seed(2897001+397*i)
    offset=torch.nn.Linear(160,2)
    with torch.no_grad():
        offset.weight.zero_()
        offset.bias.zero_()
    assert sum(p.numel()for p in offset.parameters())==322
    return offset,torch.optim.Adam(offset.parameters(),lr=.01,foreach=False)


@torch.no_grad()
def apply_rows(parent,offset):
    # This change is folded into the same two channels at evaluation.
    result=copy.deepcopy(parent).requires_grad_(False).eval()
    result.control.weight[2:].add_(offset.weight)
    result.control.bias[2:].add_(offset.bias)
    for k,x in parent.state_dict().items():
        y=result.state_dict()[k]
        if k.startswith("control."):x,y=x[:2],y[:2]
        assert torch.equal(x,y)
    return result


def update(value,opt,raw,draw,j,pool):
    ids,short,changed,target,live=[v[draw]for v in raw]
    opt.zero_grad(set_to_none=True)
    original=torch.cat((F.embedding(ids,pool),short),-1)
    ordinary=ids>=8
    difference=value(original)
    edited=value(changed)
    supervised=((edited-target).square().mean(-1)*live).sum()/live.sum().clamp_min(1)
    keep=(difference.square().mean(-1)*ordinary).sum()/ordinary.sum()
    cost=supervised+keep
    assert cost.isfinite()
    cost.backward()
    norm=torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
    if j==1:
        assert not difference.any() and not edited.any()
        if live.any():assert value.weight.grad.abs().sum()>0
    opt.step()
    integer=lambda t:round(1.e6*float(t.detach()))
    return dict(j=j,loss=integer(cost),target=integer(supervised),old=integer(keep),norm=integer(norm),
        pieces=int(ordinary.sum()),pulses=int(live.sum()),net=digest(value.state_dict()),adam=digest(opt.state_dict()))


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
    lex,pool,profile,bank,add,identity=source(h,out,i)
    baseline=course(i,"weave")
    (ids,_),receipt=pack(lex,baseline)
    facts=audit(i)
    order=list(batches(i))
    assert len(order)==STEPS and pin(exam())==DECK
    original=hidden(bank,pool,ids)
    for arm in ARMS:
        t=time.monotonic()
        raw,diagnostic=lessons(i,arm,lex,bank,pool,ids,original)
        root=folder(h,i,arm)
        root.mkdir(exist_ok=True,parents=True)
        model,opt=init(i,arm)
        cfg=dict(seed=i,arm=arm,start=2897001+397*i,first=digest(model.state_dict()),rate=10000,
             input=identity,course=pin(baseline),tape=receipt,observed=digest(raw),order=pin(order),
             total=N,steps=STEPS,batch=B,examples=int((ids>=8).sum()),comma=facts["comma"],
             deck=DECK,files=code(),version=str(torch.__version__),**diagnostic)
        if stage=="check":
            before=Current(bank,add)
            after=Current(apply_rows(bank,model),add)
            z=ids[FIRST:FIRST+B]
            x=F.embedding(z,pool)
            old=m.inspect(before,x,z>=8,"split")
            now=m.inspect(after,x,z>=8,"split")
            assert all(torch.equal(u,v)for u,v in zip(old,now,strict=True))
            for j in (1,2,3):update(model,opt,raw,order[j-1],j,pool)
            assert digest(model.state_dict())!=cfg["first"]
            after=Current(apply_rows(bank,model),add)
            v=m.inspect(after,x,z>=8,"split")
            assert torch.equal(v[2],old[2])and torch.equal(v[-1],old[-1])and not torch.equal(v[3],old[3])
            print("JOINERY",i,arm,"checked",diagnostic["matched"],flush=True)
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
            stamp0=update(model,opt,raw,order[j-1],j,pool)
            if not pre and j<=110:assert stamp0==prefix["history"][j-1]
            series.append(stamp0)
            if j in (100,STEPS):mark=checkpoint(root,cfg,series,model,opt)
        assert digest(raw)==cfg["observed"]and digest(bank.state_dict())==identity["storage"]
        assert digest(pool)==profile["surface"]
        save(path,dict(cfg=cfg,history=series,mark=mark,seconds=time.monotonic()-t,
                       cumulative=time.monotonic()-start))
        print("JOINERY",i,arm,stage,len(series),series[-1]["loss"],round(time.monotonic()-start,1),flush=True)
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
    for arg in sys.argv[4:]:train(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),stage)
