"""TANDEM. Two matched 51,788,800 parameter controls. No private parent weights."""
from pathlib import Path
import os,sys,time,math,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import book_cell,book_scan,storyport_scan
import tandem_cell as methods
from tandem_cell import torch,FAMILIES,TOTAL
import forestage_train as school
from forestage_train import read,save,pin,sha,STEPS,N,sites,old,fingerprint
from brocade_verify import ALPHABET

ROOT="v2tandem29"
COURSES=sites.ARMS
WARM=24
RATE=.0003
TOTAL_TIME=2700
RESERVE=640*2**20


def code():
    return dict(source=pin(school.code()),control=sha(Path(__file__)),
                **{s.__name__:sha(Path(s.__file__))for s in (methods,book_cell,book_scan,storyport_scan)})


def place(h,i,course,family):
    assert h.is_dir()and h.is_absolute()and h.resolve()==h and i in (1,2,3)
    assert course in COURSES and family in FAMILIES
    d=h/ROOT/str(i)/(course+"_"+family)
    assert d.resolve()==d and not any((t/".git").exists()for t in (d,*d.parents))
    return d


def guard(h,t,space=0):
    location=h/ROOT
    assert location.resolve()==location
    assert time.monotonic()-t<TOTAL_TIME and shutil.disk_usage(h).free>17*2**30+space
    assert sum(p.stat().st_size for p in location.rglob("*")if p.is_file())+space<15*2**28
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    return old.status(h,t)


def setup():
    assert sys.flags.isolated and not sys.flags.optimize
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available()and torch.cuda.is_bf16_supported()
    storyport_scan.enable()


def prepare(h,i,course,family):
    assert school.trial.check(i)==school.FRESH
    for p in (h/"v2books"/"edition1"/"alphabet.json",h/f"v2seafoldcourse{i}"/"queries.json"):
        assert p.resolve()==p
    lex=sites.Lexicon(h,i)
    net=methods.make(i,family)
    common=fingerprint({k:p.detach()for k,p in net.named_parameters()if p.ndim==2})
    cfg=dict(seed=i,course=course,family=family,engine=str(torch.__version__),alphabet=ALPHABET,
             legal=pin(lex.legal),codes=code(),width=640,layers=12,n=TOTAL,
             shared=common,first=fingerprint(net.state_dict()),deck=list(school.proof(i,course)),
             rate=RATE,warm=WARM,steps=STEPS,decay=.01,clip=1.,betas=[.9,.95],epsilon=1.e-8,
             init=677279+104729*i)
    assert sum(p.numel()for p in net.parameters()if p.requires_grad)==TOTAL
    for c in COURSES:
        for f in FAMILIES:
            prev=place(h,i,c,f)/"pre.json"
            if prev.exists():
                q=read(prev)["cfg"]
                assert q["shared"]==common and q["legal"]==cfg["legal"]
                if f==family:assert q["first"]==cfg["first"]
    return net.cuda(),lex,cfg


def optimizer(m):
    weights=[p for p in m.parameters()if p.ndim==2 and p is not m.embedding.weight]
    other=[p for p in m.parameters()if p.ndim!=2 or p is m.embedding.weight]
    assert len(weights)==48 and len(other)==25
    return torch.optim.AdamW([dict(params=weights,weight_decay=.01),dict(params=other,weight_decay=0.)],
                 lr=RATE,betas=(.9,.95),eps=1.e-8,fused=False,foreach=False)


def sample(lex,i,course,j,device='cuda'):
    batch,stream,t=sites.training(i,j,lex,course)
    assert len(stream)==N==8 and all(x[0]==0 and 0 not in x[1:]for x,_,_,_ in stream)
    info=dict(j=j,ticks=t*N,live=sum(len(x)for x,y,g,u in stream),
              pieces=sum(r>=0 for x,y,g,u in stream for r in y),
              samples=[pin(batch)]+[pin(a)for a in stream],
              ordinary=sum(q>=0 and w==1 for x,y,g,u in stream[2:4]for q,w in zip(y,u))if sites.extra(j)else 0)
    assert all(q==-100 or q==b for x,y,g,u in stream for q,b in zip(y,x[1:]))
    # No role, address, turn, source, or future label enters the network.
    def grid(k,pad):
        return torch.tensor([v[k]+[pad]*(t-len(v[k]))for v in stream],dtype=torch.long,device=device)
    return grid(0,0),grid(1,-100),info


def step(m,opt,lex,i,course,j):
    x,y,rec=sample(lex,i,course,j)
    rate=RATE*min(j/WARM,1.)*(.55+.45*math.cos(math.pi*(j-1)/(STEPS-1)))
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:g["lr"]=rate
    with torch.autocast("cuda",dtype=torch.bfloat16):loss,z,target=methods.learn(m,x,y)
    assert torch.isfinite(loss)and len(target)==rec["pieces"]
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True)
    inspect=(j in (1,STEPS)or 100<=j<=110)
    if inspect:
        values=[p.grad.detach()for p in m.parameters()]
        low=min(g.norm()for g in values)
        # Record zero gradients on any inactive individual pathway explicitly.
        assert all(layer.drive.weight.grad.norm()>0 for layer in m.layers)
        rec.update(gradient=fingerprint(values),weakest=float(low))
    opt.step()
    common,extra=methods.transitions(m,*x.shape,len(target))
    rec.update(cost=float(loss.detach()),norm=float(norm),lr=rate,
               hits=int((z.argmax(1)==target).sum()),common=common,attention=extra)
    if inspect:rec.update(model=fingerprint(m.state_dict()),optim=fingerprint(opt.state_dict()))
    return rec


def write(dest,obj):
    assert dest==dest.resolve()
    temp=dest.parent/f"{dest.name}.{os.getpid()}.{time.time_ns()}.part"
    with temp.open("xb")as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    if not dest.exists():temp.rename(dest)
    else:
        assert sha(temp)==sha(dest)
        temp.unlink()
    return sha(dest)


def state(path,limit,stamp,device):
    assert path==path.resolve()and 0<path.stat().st_size<limit and sha(path)==stamp
    return torch.load(path,map_location=device,weights_only=True)


def ready(h,i,course,family):
    d=place(h,i,course,family)
    u,v=[read(d/(name+".json"))for name in ("pre","fit")]
    m,lex,cfg=prepare(h,i,course,family)
    assert u["cfg"]==v["cfg"]==cfg and v["replay"]==10 and u["tape"]==v["tape"][:110]
    assert u["upper"]<=TOTAL_TIME and u["total"]+v["total"]<=TOTAL_TIME
    school.check_manifest(v["tape"],i,course)
    m.load_state_dict(state(d/"writer.pt",210*2**20,v["mark"],"cpu"),strict=True)
    assert fingerprint(m.state_dict())==v["tape"][-1]["model"]
    return m.requires_grad_(False).eval(),lex,v


def fit(h,i,course,family,mode):
    assert mode in ("pre","fit")
    d=place(h,i,course,family)
    d.mkdir(exist_ok=True,parents=True)
    pilot=mode=="pre"
    dest=d/(mode+".json")
    scratch=d/"restart_100.temporary"
    t=time.monotonic()
    budget=RESERVE if pilot else 215*2**20
    if dest.exists():
        assert read(dest)["cfg"]["codes"]==code()
        if not pilot:ready(h,i,course,family)
        print("TANDEM",i,course,family,mode,"verified earlier stage",flush=True)
        return
    temps=[guard(h,t,budget)]
    m,lex,cfg=prepare(h,i,course,family)
    opt=optimizer(m)
    log=[]
    if not pilot:
        early=read(d/"pre.json")
        assert early["cfg"]==cfg and early["upper"]<=TOTAL_TIME
        t-=early["total"]
        q=state(scratch,RESERVE,early["mark"],"cpu")
        assert q["cfg"]==cfg and q["log"]==early["tape"][:100]
        m.load_state_dict(q["net"],strict=True)
        opt.load_state_dict(q["opt"])
        log=q["log"]
        del q
        assert fingerprint(m.state_dict())==log[-1]["model"]
        assert fingerprint(opt.state_dict())==log[-1]["optim"]
        temps.append(guard(h,t,budget))
    begin=time.monotonic()
    for j in range(len(log)+1,111 if pilot else STEPS+1):
        row=step(m,opt,lex,i,course,j)
        log.append(row)
        if not pilot and j<=110:assert row==early["tape"][j-1]
        if j==1 or j%20==0 or j==110:
            temps.append(guard(h,t,budget))
            if j==1 or j%160==0 or j==110:
                print("TANDEM",i,course,family,j,round(row["cost"],4),row["hits"],row["pieces"],
                      temps[-1],round(time.monotonic()-begin,2),flush=True)
        if j==100:
            mark=write(scratch,dict(net=m.state_dict(),opt=opt.state_dict(),cfg=cfg,log=log))
            budget=0
    if not pilot:
        school.check_manifest(log,i,course)
        assert log[:110]==early["tape"]
        mark=write(d/"writer.pt",m.state_dict())
        restored=state(d/"writer.pt",210*2**20,mark,"cpu")
        assert fingerprint(restored)==log[-1]["model"]
    temps.append(guard(h,t))
    duration=time.monotonic()-begin
    upper=duration*(1+540/110)*1.25+90 if pilot else early["upper"]
    elapsed=time.monotonic()-t
    result=dict(cfg=cfg,tape=log,mark=mark,seconds=duration,upper=upper,warm=max(temps),
                total=elapsed if pilot else elapsed-early["total"],
                peak=torch.cuda.max_memory_allocated(),replay=0 if pilot else 10)
    save(dest,result)
    assert read(dest)==result and elapsed<=TOTAL_TIME and upper<=TOTAL_TIME
    if not pilot:
        # Remove only this run's verified restart scratch file, never historical inputs.
        assert d==place(h,i,course,family)and d.resolve()==d and scratch.resolve()==scratch
        assert sha(scratch)==early["mark"]and scratch.name=="restart_100.temporary"
        scratch.unlink()
    print("TANDEM",i,course,family,mode,round(duration,2),round(upper),result["peak"],flush=True)


if __name__=="__main__":
    setup()
    home=Path(sys.argv[1])
    i,c,f=sys.argv[3].split("/")
    fit(home,int(i),c,f,sys.argv[2])
