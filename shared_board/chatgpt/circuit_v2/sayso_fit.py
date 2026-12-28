"""SAYSO. Matched words and dose, new combinations. Train only a small command change."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sayso_cases as cases
from sayso_cases import seal,ARMS
import stanza_fit as prior
from stanza_fit import (fit,torch,read,sha,pin,save,checkpoint,snapshot,fingerprint,
                       STEPS,Vote,Receiver,NEW,Edit,Merged,initial,base,lessons)
from tagline_cell import inputs,views
ROOT="v2sayso28"
DECK="ea0dc173355f6d16a2c54c98895a72e7222cb4ab7fe396bf87114e9b08c78475"


def code():
    return dict(old=pin(prior.code()),cases=sha(Path(cases.__file__)),
                run=sha(Path(__file__)))


def model_for(a):
    assert a in ARMS
    return Edit("cross"if a in ("fixed","spread")else"adjacent")


@torch.no_grad()
def prepare(s,net,before,i,a,earlier,watch,stats):
    primary,marked=earlier
    raw=cases.data(i,primary,a)
    seq=[(text,y)for text,y,*_ in raw]
    tags=dict(**stats,order=pin(lessons.schedule(i)),spans=pin(marked))
    assert pin(seq)==tags["course"]and pin(raw)==tags["lessons"]
    N=300
    result=[]
    for k in range(0,len(seq),N):
        if k%(8*N)==0:watch()
        examples=seq[k:k+N]
        x,_,valid=s.lines([u[0]for u in examples])
        pack,address=views(net,x,valid)
        expected=before(*pack)[0]
        if k==0:
            logits,old=net(x,valid)
            assert torch.equal(logits,pack[-1])and torch.equal(old,address)
        y=torch.tensor([v for u,v in examples])
        target=torch.zeros_like(valid)
        for t in range(N):
            r,m=divmod(k+t,30)
            if m>=22:
                lo,hi=raw[k+t][2]
                if lo>=0:
                    assert hi>lo
                    target[t,lo:hi]=True
                continue
            q=22*r+m
            assert primary[q]==examples[t]
            b,e=marked[q]
            if b>=0:target[t,b:e]=True
        assert int((y<0).sum())==100 and int(target.any(1).sum())==120 and not(target&~valid).any()
        assert set(y.tolist())=={-1,0,1,2}
        result.append((*inputs(x,pack,before,"cross"),y,target,expected))
    assert len(result)==64
    tags["features"]=pin([fingerprint(p)for p in result])
    return result,tags


def place(h,i,a):
    assert h.resolve()==h and h.is_dir()and i in (1,2,3)and a in cases.ALL
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and not any((q/".git").exists()for q in d.parents)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def train(h,i,a,phase,source,pack,manifest,before):
    t=time.monotonic()
    guard(h,t)
    assert phase in ("pre","fit")and a in ARMS
    early=phase=="pre"
    d=place(h,i,a)
    d.mkdir(parents=True,exist_ok=True)
    path=d/(phase+".json")
    seed=2811450+i*7121
    torch.manual_seed(seed)
    model=model_for(a).train().requires_grad_(True)
    cfg=dict(i=i,arm=a,code=code(),source=source,start=fingerprint(model.state_dict()),
         engine=str(torch.__version__),before=lessons.measure(model,pack),seed=seed,steps=STEPS,anchor=.1,extra=.25,
         practice=0.,guided=.25,lr=.003,adjust=NEW,deck=DECK,**manifest)
    if path.exists():
        doc=read(path)
        assert doc["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,doc["mark"])
        return
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],foreach=False)
    log=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["records"])==110
        v=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(v["net"],strict=True)
        opt.load_state_dict(v["opt"])
        log=pre["records"][:100]
        assert v["log"]==pin(log)
    order=lessons.schedule(i)
    assert pin(order)==cfg["order"] and len(order)==STEPS
    for k in range(len(log)+1,111 if early else STEPS+1):
        index=order[k-1]
        entry=lessons.update(model,opt,pack[index],k,a)
        entry["block"]=index
        if k in (1,100,110,320,STEPS):
            entry["miss"]=lessons.measure(model,pack)
        if k==1 or 100<=k<=110 or k%80==0:
            entry.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            guard(h,t)
        if not early and k<=110:assert entry==pre["records"][k-1]
        log.append(entry)
        if k in (100,STEPS):
            saved=snapshot(d,k,dict(cfg=cfg,step=k,net=model.state_dict(),opt=opt.state_dict(),log=pin(log)))
    elapsed=time.monotonic()-t
    guard(h,t)
    assert pin([fingerprint(v)for v in pack])==cfg["features"]
    save(path,dict(cfg=cfg,records=log,replay=0 if early else 10,seconds=elapsed,mark=saved))
    print("SAYSO",i,a,phase,cfg["before"],log[-1]["miss"],round(elapsed,2),flush=True)


def load(h,i,a,device="cpu"):
    if a=="cross":return prior.load(h,i,"cross",device)
    d=place(h,i,a)
    pre,end=(read(d/f"{p}.json")for p in ("pre","fit"))
    cfg=end["cfg"]
    assert cfg==pre["cfg"] and cfg["deck"]==DECK and cfg["i"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert end["replay"]==10 and cfg["steps"]==STEPS and cfg["adjust"]==NEW
    assert pre["records"]==end["records"][:110] and len(end["records"])==STEPS
    assert [r["block"]for r in end["records"]]==lessons.schedule(i)
    for entry,k in ((pre,100),(end,STEPS)):
        v=checkpoint(d,k,cfg,entry["mark"])
        assert v["log"]==pin(entry["records"][:k])and fingerprint(v["net"])==entry["records"][k-1]["model"]
    vote=model_for(a)
    vote.load_state_dict(v["net"],strict=True)
    assert cfg["practice"]==0.
    return vote.eval().requires_grad_(False).to(device),end



if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert seal()==DECK
    for key in sys.argv[4:]:
        i=int(key)
        guard(h,time.monotonic())
        stats=cases.verify(i)
        floor,net,s,source=fit.source(h,out,i)
        before,basefile=initial(h,i,net)
        digest=fingerprint(before.state_dict())
        earlier=lessons.guide.materials(i)
        for x,y in (("fixed","near"),("spread","wide")):
            t=time.monotonic()
            pack,tags=prepare(s,net,before,i,x,earlier,lambda:guard(h,t),stats[x])
            tags["basefile"]=basefile
            for a in (x,y):
                assert stats[a]==stats[x]
                print("SAYSO",i,a,"ready",round(time.monotonic()-t,2),flush=True)
                train(h,i,a,sys.argv[3],source,pack,tags,before)
                assert fingerprint(before.state_dict())==digest and source["threader"]==fingerprint(net.state_dict())
            del pack
