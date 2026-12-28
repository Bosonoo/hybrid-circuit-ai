"""PLAYROOM. Reuse WORKORDER Need starts, split, optimizer, gradient and replay checks."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workorder_train as prior
from workorder_train import (read,save,sha,accel,wire,fingerprint,store,restore,STEPS,PORT,
    torch,old,TRAIN,DECK,COUNTS,validate,pin,compatibility,frozen,PINS,rows)
import playroom_cases as sites
import playroom_teach as teach
from playroom_teach import ARMS

ROOT="v2playroom28"
INDEX=(
 ("18362adb119d70994554a9faac07d4896040814180a803b92d6980eff8a2778d","dee69531a6d23e5b82c944770c2896341248100b50b4cc229b53e033fc40a6b1",918528,658798,151294,34590),
 ("c3d6ef21cb0163f32f808663b00161715e292b02eddf19c9e84f908b18123a56","31a132218623283977db47ec843546c0a95cf7387a92670a01c721cbe01de7f3",919296,661273,151772,34536),
 ("52a8d84a0e25958e155debadd08b00256f5799a53549d4b6fbb125c36060f0ce","af9091b03980367c713cb2ab0b5d059c35a460c35d5dfe53843dbc7b75db7779",921088,659721,151217,34320),
)


def proof(i,arm):
    row=INDEX[i-1]
    return (row[ARMS.index(arm)],*row[2:])


def code():
    return dict(parent=pin(prior.code()),teacher=sha(Path(teach.__file__)),
                situations=sha(Path(sites.world.__file__)),positions=sha(Path(sites.__file__)),fit=sha(Path(__file__)))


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
    assert proof(i,arm)==(sites.course(records),*v)
    assert all((r["ordinary"]>0)==sites.extra(r["j"])for r in records)


def prepare(home,out,i,a,device="cuda",training=True):
    assert a in ARMS
    net,part,opt,lex,s,base=prior.prepare(home,out,i,"need",device,training)
    assert not net.returning.weight.any()and net.inlet.workorder=="need"
    cfg=dict(base,arm=a,author="need",code=code(),twin=pin(base),
             practice=list(proof(i,a)),course=proof(i,a)[0])
    return net,part,opt,lex,s,cfg


def check(home,out,i):
    t=time.monotonic()
    guard(home,t)
    target=place(home,i,"mixed").parent/f"check{i}.json"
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
    assert checks["mixed"]["cfg"]["origin"]==checks["aligned"]["cfg"]["origin"]
    o,e=[checks[name]["first"]for name in ARMS]
    assert o["ordinary"]==e["ordinary"]>0
    for k in ("ticks","pieces","marked","live","lesson","rehearsal"):
        assert o[k]==e[k]
    if not sites.order(i)[1][3]:
        assert o==e and checks["mixed"]["raw"]==checks["aligned"]["raw"]
    else:
        assert o["samples"]!=e["samples"]and o["gradients"]!=e["gradients"]
    assert checks["mixed"]["cfg"]["twin"]==pin(
        read(prior.place(home,i,"need").parent/f"check{i}.json")["checks"]["need"]["cfg"])
    value=dict(checks=checks,engine=str(torch.__version__))
    if target.exists():assert read(target)==value
    else:save(target,value)
    print("PLAYROOM",i,"exact neutral return, future swap, both gradients",round(time.monotonic()-t,2),flush=True)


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
        print("PLAYROOM",i,arm,phase,"already complete")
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
            print("PLAYROOM",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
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
    print("PLAYROOM",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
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
