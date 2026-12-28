"""WORKORDER. Reuse the weights and timed author training protocol of FOUNDRY."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foundry_train as prior
from foundry_train import (read,save,sha,accel,wire,fingerprint,store,restore,STEPS,PORT,
                            torch,old,TRAIN,DECK,COUNTS,validate,pin)
import workorder_teach as teach
import workorder_cell as current
from workorder_teach import lab,ARMS
import switchplate_run as evidence
from loom_counts import rows

ROOT="v2workorder28"
PINS=tuple((p[1],p[1])for p in prior.PINS)


def code():
    return dict(parent=pin(prior.code()),source=pin(evidence.code()),
        speaker=sha(Path(current.speech.__file__)),cell=sha(Path(current.__file__)),
        trainer=sha(Path(__file__)),course=sha(Path(teach.__file__)))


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
    prior.check_manifest(records,i,"vary")


def frozen(net,part):
    return pin((prior.frozen(net,part),fingerprint(net.switchplate.state_dict())))


def prepare(home,out,i,a,device="cuda",training=True):
    assert a in ARMS
    net,part,opt,lex,s,source=prior.prepare(home,out,i,"vary",device,training)
    assert PORT=="focus"
    reader,rec=evidence.fit.load(home,i,"guide",device)
    r,=[v for v in rows("runs","switchplate")if v["seed"]==i and v["course"]=="guide"]
    assert rec["mark"]["file"]==r["checkpoint"]and fingerprint(reader.state_dict())==r["endpoint"]
    src=rec["cfg"]["source"]
    assert src["floor"]==fingerprint(net.floor.state_dict())and fingerprint(s.body)==src["view"]
    assert src["threader"]==fingerprint(net.threader.state_dict())and src["spelling"]==fingerprint(s.book)
    net["switchplate"]=reader
    net.inlet.workorder=a
    cfg=dict(source,arm=a,origin=pin(source),code=code(),reader=r["endpoint"],total=52730115,
             anchor=frozen(net,part))
    assert sum(p.numel()for p in net.parameters())==cfg["total"] and cfg["course"]==PINS[i-1][0]
    assert fingerprint(part.state_dict())==source["first"]
    assert sum(p.numel()for p in net.parameters()if p.requires_grad)==TRAIN*training
    return net,part,opt,lex,s,cfg


@torch.no_grad()
def compatibility(net,x,info):
    sig,_,_,current0,_,_=teach.apply_current(net,x,info)
    raw,state,v=teach.u.voltage(net.writer,x,current0)
    with lab.routed(net,"slow"):
        active,_,volt=teach.u.voltage(net.writer,x,current0)
        assert torch.equal(active,raw)and torch.equal(volt,v)
        alt=tuple(z.clone()for z in info)
        for z in alt:z[2::6]=z[2::6].roll(1,0)
        two=x.clone()
        cut=int((x[0]==2).nonzero()[1,0])+1
        assert cut<x.shape[1]
        two[0,cut:]=13
        after,_,_,other,_,_=teach.apply_current(net,two,alt)
        got,_,_=teach.u.voltage(net.writer,two,other)
        assert torch.equal(sig[:,:2],after[:,:2])and torch.equal(raw[0,:cut],got[0,:cut])
        assert not torch.equal(raw[0,cut:],got[0,cut:])
    signals,_,_,focus,g=current.listen(net,info)
    y=signals.flatten(0,1)
    z=focus.flatten(0,1)
    gain=g.flatten(0,1)
    original=net.inlet(y,info,PORT)
    assert torch.equal(original,current.drive(net,y,info,z,gain,"tool"))
    assert torch.equal(original,current.drive(net,y,info,z,torch.zeros_like(gain),"need"))
    assert not torch.equal(original,current.drive(net,y,info,z,gain,"need"))
    return fingerprint(raw)


def check(home,out,i):
    t=time.monotonic()
    guard(home,t)
    target=place(home,i,"tool").parent/f"check{i}.json"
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
    assert checks["tool"]["cfg"]["origin"]==checks["need"]["cfg"]["origin"]
    assert checks["tool"]["first"]["samples"]==checks["need"]["first"]["samples"]
    assert checks["tool"]["raw"]!=checks["need"]["raw"]
    value=dict(checks=checks,engine=str(torch.__version__))
    if target.exists():assert read(target)==value
    else:save(target,value)
    print("WORKORDER",i,"exact neutral return, future swap, both gradients",round(time.monotonic()-t,2),flush=True)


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
        print("WORKORDER",i,arm,phase,"already complete")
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
            print("WORKORDER",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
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
    print("WORKORDER",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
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
