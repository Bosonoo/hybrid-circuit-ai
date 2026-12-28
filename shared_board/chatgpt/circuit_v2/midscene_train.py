"""MIDSCENE. Reuse WORKORDER Need starts, split, optimizer, gradient and replay checks."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workorder_train as prior
from workorder_train import (read,save,sha,accel,wire,fingerprint,store,restore,STEPS,PORT,
    torch,old,TRAIN,DECK,COUNTS,validate,pin,compatibility,frozen,PINS,rows)
import midscene_cases as sites
import midscene_teach as teach
from midscene_teach import ARMS

ROOT="v2midscene28"
PROOFS=(
 ("240d33f9faf8e43a13e2a8e4e5acd7bebff1a5e12e2ec7aa7a7254ca81e000bf",1008640,681304,157043,36870),
 ("ed9b085a1815577ccf9b9098254ba128097b836d6098d59e16b7f07d0bf0c868",1009920,683821,157635,36918),
 ("eca88578653aa2affe2c0ab81ac9b0b1a134bd5269cec8a8a70bb90efec3a2cd",1011712,682903,157353,36976),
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
    assert len(records)==STEPS
    v=tuple(sum(r[q]for r in records)for q in ("ticks","live","pieces","ordinary"))
    assert PROOFS[i-1]==(sites.course(records),*v)
    assert all((r["ordinary"]>0)==sites.extra(r["j"])for r in records)


def prepare(home,out,i,a,device="cuda",training=True):
    assert a in ARMS
    net,part,opt,lex,s,base=prior.prepare(home,out,i,"need",device,training)
    assert not net.returning.weight.any()and net.inlet.workorder=="need"
    cfg=dict(base,arm=a,author="need",code=code(),twin=pin(base),
             practice=list(PROOFS[i-1]),course=PROOFS[i-1][0])
    return net,part,opt,lex,s,cfg


def check(home,out,i):
    t=time.monotonic()
    guard(home,t)
    target=place(home,i,"observe").parent/f"check{i}.json"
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
    assert checks["observe"]["cfg"]["origin"]==checks["compose"]["cfg"]["origin"]
    assert checks["observe"]["first"]["samples"]==checks["compose"]["first"]["samples"]
    assert checks["observe"]["raw"]==checks["compose"]["raw"]
    o,e=[checks[name]["first"]for name in ARMS]
    assert o["ordinary"]==e["ordinary"]>0 and o["cost"]<e["cost"]
    for k in ("ticks","pieces","marked","live","lesson","prompt","joint"):
        assert o[k]==e[k]
    assert checks["observe"]["cfg"]["twin"]==pin(
        read(prior.place(home,i,"need").parent/f"check{i}.json")["checks"]["need"]["cfg"])
    value=dict(checks=checks,engine=str(torch.__version__))
    if target.exists():assert read(target)==value
    else:save(target,value)
    print("MIDSCENE",i,"exact neutral return, future swap, both gradients",round(time.monotonic()-t,2),flush=True)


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
        print("MIDSCENE",i,arm,phase,"already complete")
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
            print("MIDSCENE",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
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
    print("MIDSCENE",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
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
