"""INTARSIA. Same paired objective. Teach with the deployed attention current."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foyer_train as baseline
import overture_teach as aux
import overture_train as prior
import followspotlive_read as live
from overture_teach import pin
ARMS=("select",)
DEPTH={"select":12}
from foyer_train import (lab,read,save,sha,accel,wire,fingerprint,store,restore,STEPS,
                         PINS,torch,TOTAL,TRAIN,PORT,old,rows,frozen)
ROOT="v2intarsia28"
POSITIONS=(
   "2884bed774e7886746a8aec65d7647f7369440ad57d1ba953410d69a7eea4b31",
   "286940a911fa3374958c08af1bb8d46f81ab7c14effd28eb169017548e7a70d3",
   "8fe1189b94dd25bf58e5fdc2a6e2e73dfa3e6d2cd867ff9af2cffc24204dcf56",
)


def code():
    return {**live.scripts(),**prior.code(),"intarsia_train":sha(Path(__file__))}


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


def connect(net,part,filter0,arm,device):
    """Share the exact original parameters with the existing Adam parameter groups."""
    assert arm=="select"
    old_goal=net.writer.goal
    assert part.writer.goal is old_goal
    with torch.random.fork_rng(devices=[]):
        expanded=live.voice.Focus(old_goal,filter0,arm).to(device)
    for key in ("lag","contacts","update","attend","send","tap"):
        setattr(expanded,key,getattr(old_goal,key))
    expanded.train(old_goal.training)
    expanded.filter.eval().requires_grad_(False)
    net.writer.goal=expanded
    assert set(expanded.parameters())==set(old_goal.parameters())|set(filter0.parameters())
    assert not set(filter0.parameters())&set(part.parameters())
    assert set(part.parameters())<=set(net.parameters())


def prepare(home,out,i,arm,device="cuda",training=True):
    assert arm in ARMS
    net,part,opt,lex,s,source=prior.prepare(home,out,i,"contrast",device,training)
    orig=read(prior.place(home,i,"contrast")/"fit.json")
    assert orig["cfg"]==source and orig["repeat"]==10
    control,=[r for r in rows("fits","overture")if r["seed"]==i and r["arm"]=="contrast"]
    assert control["model"]==orig["mark"]["model"]and source["first"]==control["start"]
    selector,supply=live.inputs(home,i)
    ref=[r for r in rows("writers","followspotlive")if r["seed"]==i]
    assert {r["arm"]for r in ref}=={"uniform","select"} and len(ref)==2
    assert all(all(r[k]==v for k,v in supply.items())for r in ref)
    connect(net,part,selector,arm,device)
    assert fingerprint(part.state_dict())==source["first"]
    assert sum(p.numel()for p in net.parameters())==TOTAL+8578==52721688
    assert sum(p.numel()for p in net.parameters()if p.requires_grad)==TRAIN*training
    if training:
        assert set(p for g in opt.param_groups for p in g["params"])==set(part.parameters())
        assert all(p.requires_grad for p in part.parameters())
    cfg=dict(source,arm=arm,code=code(),timecourse="select",total=TOTAL+8578,
             anchor=frozen(net,part),fixed=wire.flat(net.writer,part.writer),
             legacy=source["fixed"],reference=control["model"],selector=supply)
    return net,part,opt,lex,s,cfg


def check_manifest(records,i,arm):
    assert arm in ARMS
    lab.check_manifest(records,i,"slow")
    assert pin([r["indexes"]for r in records])==POSITIONS[i-1]
    assert sum(r["choices"]for r in records)==960


@torch.no_grad()
def check(home,out,i):
    # Re-run the original neutral graph, causality and serial/parallel checks.
    prior_path=baseline.place(home,i,"slow")
    saved=prior_path.parent/f"check{i}.json"
    expected=sha(saved)
    start=time.monotonic()
    guard(home,start)
    baseline.check(home,out,i)
    assert sha(saved)==expected
    net,part,_,lex,s,cfg=prepare(home,out,i,ARMS[0])
    old=read(prior_path/"fit.json")
    first=lab.packet(i,1,lex,s,"cuda","slow")
    x,(row,t,req,y,g),obs,marker=first
    assert marker==old["tape"][0]["samples"]
    pairs=aux.indices(first,1)
    assert len(pairs)==2
    scores,mode,prime,current,enabled,begin=lab.apply_current(net,x,obs)
    before=baseline.read(saved)
    raw,state,v=baseline.u.voltage(net.writer,x,current)
    with lab.routed(net,"slow"):
        a,b,c=baseline.u.voltage(net.writer,x,current)
    assert torch.equal(raw,a) and torch.equal(v,c)
    assert fingerprint(lab.inherited(state))==fingerprint(lab.inherited(b))
    assert fingerprint(raw)==before["start"]
    assert b[-2][-1].shape==(len(x),32)
    net.writer.goal.method="uniform"
    with lab.routed(net,"slow"):
        b0,t0,h0=baseline.u.voltage(net.writer,x,current)
    assert torch.equal(b0,a)and torch.equal(c,h0)
    # FOYER saved the original unhooked FAST trace in its check receipt.
    # First reproduce it, then compare uniform against the matching SLOW trace.
    current_goal=net.writer.goal
    net.writer.goal=part.writer.goal
    try:
        with lab.routed(net,"fast"):
            legacy,fast_state,fast_v=baseline.u.voltage(net.writer,x,current)
        assert fingerprint(fast_state)==before["clock"]
        with lab.routed(net,"slow"):
            old_raw,old_state,old_v=baseline.u.voltage(net.writer,x,current)
        assert fingerprint(old_state)!=before["clock"]
        assert torch.equal(legacy,old_raw)and torch.equal(old_raw,b0)
        assert torch.equal(fast_v,old_v)and torch.equal(old_v,h0)
        assert fingerprint(lab.inherited(t0))==fingerprint(old_state)
    finally:
        net.writer.goal=current_goal
    assert fingerprint(lab.inherited(lab.inherited(t0)))==fingerprint(lab.inherited(lab.inherited(b)))
    net.writer.goal.method="both"
    net.returning.weight.copy_(torch.eye(640,128,device=x.device)*.5)
    later=x.clone()
    half=x.shape[1]//2
    later[:,half:]=13
    with lab.routed(net,"slow"):
        u,_,_=baseline.u.voltage(net.writer,x,current)
        u1,_,_=baseline.u.voltage(net.writer,later,current)
    net.returning.weight.zero_()
    assert torch.equal(u[:,:half],u1[:,:half]) and not torch.equal(u,raw)
    assert fingerprint(scores)==before["memory"]and fingerprint(part.state_dict())==cfg["first"]
    assert not net.returning.weight.any()
    location=home/ROOT
    location.mkdir(exist_ok=True)
    target=location/f"check{i}.json"
    checks=dict(cfg=cfg,parent=expected,engine=str(torch.__version__),pairs=pin(pairs))
    if target.exists():assert read(target)==checks
    else:save(target,checks)
    print("INTARSIA",i,"verified",len(pairs),guard(home,start),flush=True)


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
        print("INTARSIA",i,arm,phase,"already complete")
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
        packet=lab.packet(i,j,lex,s,"cuda","slow")
        entry=aux.step(net,part,opt,packet,j,"contrast")
        if j==1:
            start=read(baseline.place(home,i,"slow")/"fit.json")["tape"][0]
            assert entry["original"]==round(start["cost"]*1.e6)
            assert entry["indexes"]==check["pairs"]
            assert all(p.grad is None for p in net.writer.goal.filter.parameters())
            assert all(entry[k]==read(prior.place(home,i,"contrast")/"fit.json")["tape"][0][k]
                       for k in ("original","emphasis","contrast","choices","indexes"))
            assert all(entry[z]==start[z]for z in ("terms","samples","prompt","precise","source"))
        if j==1 or 100<=j<=110 or j==STEPS:
            entry.update(model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        rows.append(entry)
        if not j%40 or j in (1,100,110):
            temps.append(guard(home,t))
            print("INTARSIA",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
                  round(time.monotonic()-begin,1),temps[-1],flush=True)
        if j in (100,STEPS):mark=store(d,part,opt,cfg,rows)
        if not pilot and j==110:assert rows==earlier["tape"]
    if not pilot:check_manifest(rows,i,arm)
    assert frozen(net,part)==cfg["anchor"]
    seconds=time.monotonic()-begin
    upper=seconds*STEPS*1.25/110+180 if pilot else earlier["upper"]
    assert wire.flat(net.writer,part.writer)==cfg["fixed"]
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    temps.append(guard(home,t))
    save(loc,dict(cfg=cfg,tape=rows,mark=mark,upper=upper,seconds=seconds,total=time.monotonic()-t,
                  peak=torch.cuda.max_memory_allocated(),warm=max(temps),repeat=0 if pilot else 10))
    print("INTARSIA",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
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
    check_manifest(rows,i,arm)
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
