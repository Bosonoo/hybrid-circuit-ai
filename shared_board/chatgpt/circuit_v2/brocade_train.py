"""BROCADE. Local full-history OPEN pilot, deterministic fresh-process replay."""
from pathlib import Path
import hashlib,sys,os,math,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyport_scan as accel
import damask_fit as prior
import brocade_teach as lab
import loom_read as old
from brocade_teach import c,u,ctl,torch,nn,PINS
from damask_fit import digest,save,read,sha,wire

ROOT="v2brocade27"
GATE=77521
TOTAL=wire.AMOUNT+12490+GATE
TRAIN=wire.CHANGE+12490+GATE
STEPS=ctl.STEPS


def code():
    return dict(**prior.code(),**{key:sha(Path(__file__).with_name(key+".py"))for key in
           ("brocade_events","brocade_cases","brocade_verify","brocade_cell","brocade_teach",
            "brocade_train","hemstitch_cases","storyport_scan","worldschool_clock")})


def place(home,i,arm):
    assert home==home.resolve()and home.is_dir()and not any((x/".git").exists()for x in (home,*home.parents))
    assert i in (1,2,3) and arm in u.ARMS
    p=home/ROOT/(arm+str(i))
    assert p==p.resolve()
    return p


def guard(home,begin):
    assert time.monotonic()-begin<3600
    d=home/ROOT
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())<1024*2**20
    return old.status(home,begin)


def to_host(obj):
    if torch.is_tensor(obj):return obj.detach().cpu()
    if isinstance(obj,dict):return type(obj)((k,to_host(v))for k,v in obj.items())
    if isinstance(obj,(tuple,list)):return type(obj)(to_host(x)for x in obj)
    return obj


def fingerprint(obj):
    return digest(to_host(obj))


def prepare(home,out,i,arm,device="cuda",training=True):
    assert arm in u.ARMS
    core,s=prior.setup(home,i,device,training)
    lex=ctl.Lexicon(home,i)
    floor,source=prior.load(s,out,i,"residual")
    assert c.pin(ctl.tests(i))==PINS[i-1][0]
    seed=1378917+i*91
    torch.manual_seed(seed)
    net=nn.ModuleDict(dict(writer=core,floor=floor,relay=u.Relay(s.book)))
    part=nn.ModuleDict(dict(writer=wire.select(core),floor=floor,relay=net.relay))
    net.to(device)
    part.requires_grad_(training)
    assert sum(p.numel()for p in net.parameters())==TOTAL==52554171
    assert sum(p.numel()for p in part.parameters())==TRAIN==4614299
    assert sum(p.numel()for p in net.parameters()if p.requires_grad)==TRAIN*training
    assert fingerprint(floor.state_dict())==source["state"]
    opt=None
    if training:
        opt=torch.optim.Adam([dict(params=t.parameters(),lr=lr)for t,lr in
             zip(part.values(),lab.RATE,strict=True)],foreach=False)
    net.train(training)
    cfg=dict(i=i,arm=arm,seed=seed,total=TOTAL,adjust=TRAIN,code=code(),source=source,
             original=wire.PARENTS[i-1],fixed=wire.flat(core,part.writer),
             first=fingerprint(part.state_dict()),pins=list(PINS[i-1]),steps=STEPS,batch=lab.N,
             rates=list(lab.RATE),loss=list(lab.LOSS),alphabet=ctl.ALPHABET,clip=1.)
    return net,part,opt,lex,s,cfg


def check(home,out,i):
    # No optimizer step. Compare native outputs, learned deposits and
    # future independence before admitting a complete course.
    t=time.monotonic()
    guard(home,t)
    net,part,opt,lex,s,cfg=prepare(home,out,i,u.ARMS[0])
    accel.check()
    accel.enable()
    d=home/ROOT
    d.mkdir(exist_ok=True)
    x,idx,obs,teacher,marker=lab.packet(i,1,lex,s,"cuda")
    with torch.no_grad():
        raw,state,v=u.voltage(net.writer,x)
        y,rest=net.writer(x)
        assert torch.equal(raw,y)
        assert all(torch.equal(a,b)for p,q in zip(state,rest,strict=True)
                   for a,b in zip(p,q,strict=True))
        edge=net.floor.initial(len(x))
        for k in range(4):
            seen=tuple(a[k::4]for a in obs)
            a,m,_,q=net.floor(edge,seen)
            b,(sig,mode),(_,_,query)=u.contact(net.floor,edge,seen)
            assert torch.equal(a,b)and torch.equal(q,query)and torch.equal(m,mode)
            edge=a
        cand=x.clone()
        cand[:,30:]=x[:,30:].flip(0)
        early=u.voltage(net.writer,cand)
        assert torch.equal(raw[:,:30],early[0][:,:30])and torch.equal(v[:,:30],early[2][:,:30])
        assert torch.isfinite(raw).all()and bool((raw!=early[0]).any())
        ref=dict(i=i,cfg=cfg,start=fingerprint(raw),early=fingerprint(v[:,:30]),
                 last=fingerprint(edge),clock=fingerprint(state),engine=str(torch.__version__))
    f=d/f"check{i}.json"
    if f.exists():assert read(f)==ref
    else:save(f,ref)
    print("BROCADE",i,"check",TOTAL,TRAIN,ref["start"][:16],guard(home,t),flush=True)


def store(d,part,opt,cfg,rows):
    n=len(rows)
    assert n in (100,STEPS)
    # Keep a full restart file. The fixed coefficients are addressed by SHA.
    obj=to_host(dict(cfg=cfg,net=part.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                     gpu=torch.cuda.get_rng_state(),engine=str(torch.__version__),tape=rows))
    mark=dict(digest=digest(obj),model=digest(obj["net"]),at=n,rows=c.pin(rows))
    assert mark["model"]==rows[-1]["model"]and digest(obj["opt"])==rows[-1]["optim"]
    p=d/f"step{n}.pt"
    if p.exists():
        assert digest(torch.load(p,map_location="cpu",weights_only=True))==mark["digest"]
    else:save(p,obj)
    mark["file"]=sha(p)
    if p.with_suffix(".json").exists():assert read(p.with_suffix(".json"))==mark
    else:save(p.with_suffix(".json"),mark)
    return mark


def restore(d,part,cfg,at,opt=None):
    p=d/f"step{at}.pt"
    mark=read(p.with_suffix(".json"))
    assert mark["file"]==sha(p)and mark["at"]==at
    obj=torch.load(p,map_location="cpu",weights_only=True)
    assert mark["digest"]==digest(obj) and cfg==obj["cfg"]
    rows=obj["tape"]
    assert mark["rows"]==c.pin(rows)and len(rows)==at
    part.load_state_dict(obj["net"],strict=True)
    assert mark["model"]==fingerprint(part.state_dict())==rows[-1]["model"]
    if opt is not None:
        assert obj["engine"]==str(torch.__version__)
        opt.load_state_dict(obj["opt"])
        assert fingerprint(opt.state_dict())==rows[-1]["optim"]
        torch.set_rng_state(obj["rng"])
        torch.cuda.set_rng_state(obj["gpu"])
    return rows


def fit(home,out,i,arm,phase):
    assert phase in ("pre","fit")
    t=time.monotonic()
    guard(home,t)
    d=place(home,i,arm)
    loc=d/(phase+".json")
    net,part,opt,lex,s,cfg=prepare(home,out,i,arm)
    check=read(d.parent/f"check{i}.json")
    assert check["cfg"]==dict(cfg,arm=u.ARMS[0])and check["engine"]==str(torch.__version__)
    if loc.exists():
        assert read(loc)["cfg"]==cfg
        print("BROCADE",i,arm,phase,"already complete")
        return
    d.mkdir(exist_ok=True)
    accel.enable()
    pilot=phase=="pre"
    if pilot:rows=[]
    else:
        earlier=read(d/"pre.json")
        assert earlier["cfg"]==cfg and earlier["upper"]<=3600
        rows=restore(d,part,cfg,100,opt)
        assert rows==earlier["tape"][:100]
    begin=time.monotonic()
    temps=[guard(home,t)]
    for j in range(len(rows)+1,(110 if pilot else STEPS)+1):
        packet=lab.packet(i,j,lex,s,"cuda")
        entry=lab.step(net,part,opt,packet,j,arm=="coupled",identity=j==1)
        if j==1 or 100<=j<=110 or j==STEPS:
            entry.update(model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        rows.append(entry)
        if not j%40 or j in (1,100,110):
            temps.append(guard(home,t))
            print("BROCADE",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
                  round(time.monotonic()-begin,1),temps[-1],flush=True)
        if j in (100,STEPS):mark=store(d,part,opt,cfg,rows)
        if not pilot and j==110:assert rows==earlier["tape"]
    if not pilot:lab.check_manifest(rows,i)
    seconds=time.monotonic()-begin
    upper=seconds*STEPS*1.25/110+180 if pilot else earlier["upper"]
    assert wire.flat(net.writer,part.writer)==cfg["fixed"]
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    temps.append(guard(home,t))
    save(loc,dict(cfg=cfg,tape=rows,mark=mark,upper=upper,seconds=seconds,total=time.monotonic()-t,
                  peak=torch.cuda.max_memory_allocated(),warm=max(temps),repeat=0 if pilot else 10))
    print("BROCADE",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
          "peak MiB",torch.cuda.max_memory_allocated()//2**20,"warm",max(temps),flush=True)
    assert upper<=3600


def ready(home,out,i,arm,device="cuda"):
    d=place(home,i,arm)
    early,whole=(read(d/f"{p}.json")for p in ("pre","fit"))
    assert early["tape"]==whole["tape"][:110]and whole["repeat"]==10
    net,part,_,lex,s,cfg=prepare(home,out,i,arm,device,False)
    assert cfg==early["cfg"]==whole["cfg"]and whole["upper"]<=3600
    rows=restore(d,part,cfg,STEPS)
    assert rows==whole["tape"]
    lab.check_manifest(rows,i)
    assert wire.flat(net.writer,part.writer)==cfg["fixed"]
    return net,lex,s,dict(cfg=cfg,pre=sha(d/"pre.json"),fit=sha(d/"fit.json"),
                          model=whole["mark"]["model"],last=whole["mark"]["file"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    mode=sys.argv[3]
    for key in sys.argv[4:]:
        if mode=="check":check(home,out,int(key))
        else:
            i,a=key.split("/")
            fit(home,out,int(i),a,mode)
