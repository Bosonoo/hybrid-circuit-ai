"""FOYER. Test two paths at fixed capacity with exactly matched whole conversations."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foyer_teach as lab
import keystone_train as parent
import keystone_read as reference
import treadle_fit as carry
import threader2_fit as sel
from bobbin_train import old,read,save,sha,digest,accel,wire,fingerprint,store,restore,STEPS
from stagecall_teach import torch,nn,u,c,ctl,PINS
from foyer_teach import ARMS,DEPTH
from loom_counts import rows

ROOT="v2foyer28"
PORT="focus"
TOTAL=52713110
TRAIN=4734929


def code():
    return {**reference.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
        ("reed_cases","playhouse_cases","playhouse_teach","stagecall_cases","stagecall_teach","foyer_train","foyer_teach","book_pledge","book_scan","longview_cell")}}


def place(home,i,arm):
    assert home==home.resolve()and home.is_dir()and not any((x/".git").exists()for x in (home,*home.parents))
    assert i in (1,2,3) and arm in ARMS
    p=home/ROOT/(arm+str(i))
    assert p==p.resolve()
    return p


def guard(home,begin):
    assert time.monotonic()-begin<3600
    d=home/ROOT
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())<2560*2**20
    return old.status(home,begin)


def frozen(net,part):
    return c.pin([wire.flat(net.writer,part.writer),*[fingerprint(h.state_dict())for h in
                   (net.floor,net.threader,net.treadle)]])


def prepare(home,out,i,arm,device="cuda",training=True):
    assert arm in ARMS
    net,lex,s,parent_record=parent.ready(home,out,i,"before",device)
    step,history=carry.load(home,i,"carry",device)
    r,=[v for v in rows("runs","treadle")if v["arm"]=="carry"and v["seed"]==i]
    assert fingerprint(step.state_dict())==history["rows"][-1]["net"] and history["mark"]["file"]==r["final"]
    gate,paper=sel.load(home,i,"rc",device)
    assert fingerprint(s.body.cpu())==paper["cfg"]["view"]
    reader,=[v for v in rows("fits","threader2")if v["seed"]==i and v["arm"]=="rc"]
    assert fingerprint(gate.state_dict())==reader["model"]and paper["mark"]["file"]==reader["final"]
    net["treadle"]=step
    net["threader"]=gate
    ref,=[v for v in rows("writers","keystone")if v["seed"]==i and v["arm"]=="before"]
    assert fingerprint(net.state_dict())==ref["model"]
    assert parent_record["last"]==ref["last"]and parent_record["model"]==ref["learned"]
    net.writer.goal=lab.extend(net.writer.goal)
    assert fingerprint(net.state_dict())==ref["model"]
    start=17185336+i
    torch.manual_seed(start)
    net["returning"]=lab.link(device)
    both=nn.ModuleList((net.inlet,net.returning))
    part=nn.ModuleDict(dict(writer=wire.select(net.writer),relay=net.relay,inlet=both))
    net.eval().requires_grad_(False)
    part.train(training).requires_grad_(training)
    assert sum(p.numel()for p in net.parameters())==TOTAL
    assert sum(p.numel()for p in part.parameters())==TRAIN
    assert sum(p.numel()for p in net.parameters()if p.requires_grad)==TRAIN*training
    opt=None
    if training:
        opt=torch.optim.Adam([dict(params=m.parameters(),lr=best)
             for m,best in zip(part.values(),lab.RATE,strict=True)],foreach=False)
    cfg=dict(i=i,arm=arm,code=code(),seed=start,total=TOTAL,adjust=TRAIN,port=PORT,
             first=fingerprint(part.state_dict()),fixed=wire.flat(net.writer,part.writer),
             anchor=frozen(net,part),original=ref["model"],exchange=list(PINS[i-1]),
             inherit=c.pin(parent_record),read=reader["final"],carry=r["final"],steps=STEPS,
             speed=lab.RATES,batch=lab.N,rates=list(lab.RATE),loss=list(lab.LOSS),passes=lab.PASSES,
             alphabet=ctl.ALPHABET,clip=1.)
    return net,part,opt,lex,s,cfg


@torch.no_grad()
def check(home,out,i):
    t=time.monotonic()
    guard(home,t)
    net,part,opt,lex,s,cfg=prepare(home,out,i,ARMS[0])
    with torch.enable_grad():
        accel.check()
    accel.enable()
    d=home/ROOT
    d.mkdir(exist_ok=True)
    x,(row,tick,req,y,g),obs,marker=lab.packet(i,1,lex,s,"cuda",ARMS[0])
    p=lab.packet(i,1,lex,s,"cuda",ARMS[1])
    assert torch.equal(x,p[0])and marker==p[3]
    assert all(torch.equal(k,l)for k,l in zip((row,tick,req,y,g),p[1],strict=True))
    sig,mode,prime,current,enabled,begin=lab.apply_current(net,x,obs)
    assert enabled.sum()==len(tick)and enabled[row,tick].all()and torch.equal(begin[row,tick]-1,req)
    assert current.abs().max()>0. and not current[~enabled].any()
    raw,state,v=u.voltage(net.writer,x,current)
    grown=net.writer.goal
    # Direct parity against unmodified goal with the extra memory removed.
    with torch.random.fork_rng(devices=[]):
        old_goal=lab.Goal(640,grown.mode,grown.fast).to(x.device)
    old_goal.load_state_dict(grown.state_dict(),strict=True)
    net.writer.goal=old_goal
    raw0,state0,v0=u.voltage(net.writer,x,current)
    net.writer.goal=grown
    assert torch.equal(v0,v)and torch.equal(raw0,raw)
    assert fingerprint(state0)==fingerprint(lab.inherited(state))
    assert state[-2][-1].shape==(len(x),128)
    assert torch.isfinite(raw).all()and torch.isfinite(v).all()
    for arm in ARMS:
        with lab.routed(net,arm):
            a,b,d1=u.voltage(net.writer,x,current)
        assert torch.equal(raw,a)and torch.equal(v,d1)and fingerprint(state0)==fingerprint(lab.inherited(b))
    # Probe a nonzero link, then discard that probe. Altering a later owner
    # or response cannot change anything before the point of divergence.
    net.returning.weight[:,:].copy_(torch.eye(640,lab.WIDTH,device=x.device)*.5)
    active=[]
    edit=x.clone()
    half=edit.size(1)//2
    edit[:,half:]=13
    for arm in ARMS:
        with lab.routed(net,arm):
            change=u.voltage(net.writer,x,current)[0]
            modified=u.voltage(net.writer,edit,current)[0]
        assert torch.equal(change[:,:half],modified[:,:half])
        assert (change[:,half:]!=modified[:,half:]).any()
        assert (raw[row,tick]!=change[row,tick]).any()
        active.append(fingerprint(change))
        with lab.routed(net,arm,cut=True):
            assert torch.equal(raw,u.voltage(net.writer,x,current)[0])
    assert len(set(active))==2
    net.returning.weight.zero_()
    # Compare causal serial TREADLE and a finite training history, with and
    # without a perturbation to the last event. Authors always run serially.
    inp=lab.answer(net,x[row,tick],v[row,tick],prime[row,req],sig[row,req],mode[row,req])
    full=lab.serial(net.treadle,*inp)
    approx=lab.parallel(net.treadle,*inp)
    age=torch.arange(len(row),device=x.device)
    pos=age-(age*inp[2]).cummax(dim=0).values
    assert (full[pos<lab.PASSES]-approx[pos<lab.PASSES]).abs().max()<5.e-4
    edit=inp[0].clone()
    n=len(edit)//2
    edit[n:]=0.
    alt=lab.parallel(net.treadle,edit,*inp[1:])
    assert torch.equal(approx[:n],alt[:n])
    delta=int((full.argmax(1)!=approx.argmax(1)).sum())
    assert frozen(net,part)==cfg["anchor"]and fingerprint(part.state_dict())==cfg["first"]
    ref=dict(i=i,cfg=cfg,start=fingerprint(raw),memory=fingerprint(sig),clock=fingerprint(state),
             tags=marker,perturbation=active,err=float((full-approx).abs().max()),changed=delta,n=len(row),
             engine=str(torch.__version__))
    f=d/f"check{i}.json"
    if f.exists():assert read(f)==ref
    else:save(f,ref)
    print("FOYER",i,"checked",TOTAL,TRAIN,delta,len(row),guard(home,t),flush=True)


def fit(home,out,i,arm,phase):
    assert phase in ("pre","fit")
    t=time.monotonic()
    guard(home,t)
    d=place(home,i,arm)
    loc=d/(phase+".json")
    net,part,opt,lex,s,cfg=prepare(home,out,i,arm)
    check=read(d.parent/f"check{i}.json")
    assert check["cfg"]==dict(cfg,arm=ARMS[0])and check["engine"]==str(torch.__version__)
    if loc.exists():
        assert read(loc)["cfg"]==cfg
        print("FOYER",i,arm,phase,"already complete")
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
        packet=lab.packet(i,j,lex,s,"cuda",arm)
        entry=lab.step(net,part,opt,packet,j,arm)
        if j==1 or 100<=j<=110 or j==STEPS:
            entry.update(model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        rows.append(entry)
        if not j%40 or j in (1,100,110):
            temps.append(guard(home,t))
            print("FOYER",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
                  round(time.monotonic()-begin,1),temps[-1],flush=True)
        if j in (100,STEPS):mark=store(d,part,opt,cfg,rows)
        if not pilot and j==110:assert rows==earlier["tape"]
    if not pilot:lab.check_manifest(rows,i,arm)
    assert frozen(net,part)==cfg["anchor"]
    seconds=time.monotonic()-begin
    upper=seconds*STEPS*1.25/110+180 if pilot else earlier["upper"]
    assert wire.flat(net.writer,part.writer)==cfg["fixed"]
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    temps.append(guard(home,t))
    save(loc,dict(cfg=cfg,tape=rows,mark=mark,upper=upper,seconds=seconds,total=time.monotonic()-t,
                  peak=torch.cuda.max_memory_allocated(),warm=max(temps),repeat=0 if pilot else 10))
    print("FOYER",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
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
    lab.check_manifest(rows,i,arm)
    assert wire.flat(net.writer,part.writer)==cfg["fixed"]
    assert frozen(net,part)==cfg["anchor"]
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
