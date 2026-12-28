"""PLOTPOINT. Reuse WORKORDER Need starts, split, optimizer, gradient and replay checks."""
from pathlib import Path
import sys,time,shutil,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workorder_train as prior
from workorder_train import (read,save,sha,accel,wire,fingerprint,store,restore,STEPS,PORT,
    torch,old,TRAIN,DECK,COUNTS,validate,pin,compatibility,frozen,PINS,rows)
import plotpoint_sites as sites
import plotpoint_teach as teach
from plotpoint_teach import ARMS

ROOT="v2plotpoint28"
PROOFS=(
 ("f075204889f55ced77ceee9634941893bd24e4afc9fd2880d797c4a8ddcb7973",51763,2727,1280,2727),
 ("76a076cb5b090d39f236afe59181547d8ce4dc4cacd2d4b61e196f3dae1734dc",52111,2725,1280,2725),
 ("974475d5a250a02fa0f3386e918b99aa94852b142fa5b5ba2a676abdd044d5dc",51890,2720,1280,2720),
)


def code():
    return dict(parent=pin(prior.code()),teacher=sha(Path(teach.__file__)),
                positions=sha(Path(sites.__file__)),fit=sha(Path(__file__)))


def place(home,i,a):
    assert home==home.resolve()and home.is_dir()and not any((x/".git").exists()for x in (home,*home.parents))
    assert i in (1,2,3)and a in ARMS
    p=home/ROOT/(a+str(i))
    assert p==p.resolve()
    return p


def guard(home,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(home).free>17*2**30
    assert sum(p.stat().st_size for p in (home/ROOT).rglob("*")if p.is_file())<2560*2**20
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    return old.status(home,t)


def check_manifest(records,i,arm):
    assert arm in ARMS
    prior.check_manifest(records,i,"need")
    d=hashlib.sha256()
    for z in records:d.update(z["placement"].encode("ascii"))
    for a in ARMS:
        keys=["changing",*[a+"_"+k for k in ("problem","effect","ending")]]
        actual=tuple(sum(v[k]for v in records)for k in keys)
        assert PROOFS[i-1]==(d.hexdigest(),*actual)


def prepare(home,out,i,a,device="cuda",training=True):
    assert a in ARMS
    net,part,opt,lex,s,base=prior.prepare(home,out,i,"need",device,training)
    assert not net.returning.weight.any()and net.inlet.workorder=="need"
    cfg=dict(base,arm=a,author="need",code=code(),twin=pin(base),
             spread=list(PROOFS[i-1]),fraction=sites.SHARE)
    return net,part,opt,lex,s,cfg


def check(home,out,i):
    t=time.monotonic()
    guard(home,t)
    target=place(home,i,"offset").parent/f"check{i}.json"
    target.parent.mkdir(exist_ok=True)
    checks={}
    accel.enable()
    for a in ARMS:
        net,part,opt,lex,s,cfg=prepare(home,out,i,a)
        pack=teach.packet(i,1,lex,s,"cuda",a)
        value=compatibility(net,pack[0],pack[2])
        entry=teach.step(net,part,opt,pack,1)
        assert all(p.grad is None for p in net.writer.goal.filter.parameters())
        assert entry["return_grad"]>0 and fingerprint(part.state_dict())!=cfg["first"]
        assert frozen(net,part)==cfg["anchor"]
        checks[a]=dict(cfg=cfg,raw=value,first=entry)
        del net,part,opt,lex,s,pack
        guard(home,t)
    assert checks["offset"]["cfg"]["origin"]==checks["branch"]["cfg"]["origin"]
    assert checks["offset"]["first"]["samples"]==checks["branch"]["first"]["samples"]
    assert checks["offset"]["raw"]==checks["branch"]["raw"]
    assert checks["offset"]["first"]==checks["branch"]["first"]
    prior0=read(prior.place(home,i,"need").parent/f"check{i}.json")["checks"]["need"]
    assert checks["offset"]["cfg"]["twin"]==pin(prior0["cfg"]) and prior0["raw"]==checks["offset"]["raw"]
    assert all(checks["branch"]["first"][k]==v for k,v in prior0["first"].items())
    value=dict(checks=checks,engine=str(torch.__version__))
    if target.exists():assert read(target)==value
    else:save(target,value)
    print("PLOTPOINT",i,"exact neutral return, future swap, both gradients",round(time.monotonic()-t,2),flush=True)


def fit(home,out,i,arm,phase):
    assert phase in ("pre","fit")
    t=time.monotonic()
    guard(home,t)
    d=place(home,i,arm)
    loc=d/(phase+".json")
    net,part,opt,lex,s,cfg=prepare(home,out,i,arm)
    check=read(d.parent/f"check{i}.json")
    assert check["checks"][arm]["cfg"]==cfg and check["engine"]==str(torch.__version__)
    if loc.exists():
        assert read(loc)["cfg"]==cfg
        print("PLOTPOINT",i,arm,phase,"already complete")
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
        packet=teach.packet(i,j,lex,s,"cuda",arm)
        entry=teach.step(net,part,opt,packet,j)
        if j==1:assert entry==check["checks"][arm]["first"]
        if j==1 or 100<=j<=110 or j==STEPS:
            entry.update(model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        rows.append(entry)
        if not j%40 or j in (1,100,110):
            temps.append(guard(home,t))
            print("PLOTPOINT",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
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
    print("PLOTPOINT",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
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
