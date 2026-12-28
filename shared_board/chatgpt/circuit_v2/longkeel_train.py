"""LONGKEEL. Vary only the number of trainable recurrent layers in the Aligned course."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playroom_train as origin
from playroom_train import (torch,wire,fingerprint,read,save,sha,accel,store,restore,STEPS,PORT,old,TRAIN,
     DECK,COUNTS,validate,pin,compatibility,frozen,rows,sites)
import longkeel_teach as teach

ROOT="v2longkeel28"
DEPTH={"three":3,"twelve":12}
ARMS=tuple(DEPTH)
TOTAL={"three":12929489,"twelve":49805009}


def proof(i,a):
    assert a in ARMS
    return origin.proof(i,"aligned")


def code():
    return dict(previous=pin(origin.code()),trainer=sha(Path(teach.__file__)),fit=sha(Path(__file__)))


def place(home,i,a):
    assert home==home.resolve()and home.is_dir()and not any((x/".git").exists()for x in (home,*home.parents))
    assert i in (1,2,3)and a in ARMS
    p=home/ROOT/(a+str(i))
    assert p==p.resolve()
    return p


def guard(home,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(home).free>17*2**30
    assert sum(p.stat().st_size for p in (home/ROOT).rglob("*")if p.is_file())<5*2**30
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    return old.status(home,t)


def check_manifest(records,i,arm):
    assert arm in ARMS
    assert len(records)==STEPS
    v=tuple(sum(r[q]for r in records)for q in ("ticks","live","pieces","ordinary"))
    assert proof(i,arm)==(sites.course(records),*v)
    assert all((r["ordinary"]>0)==sites.extra(r["j"])for r in records)


def anchor(home,i):
    d=origin.place(home,i,"aligned")
    x,y=[read(d/(v+".json"))for v in ("pre","fit")]
    r,=[v for v in rows("fits","playroom")if v["arm"]=="aligned"and v["seed"]==i]
    assert x["mark"]["file"]==r["checkpoint"]==sha(d/"step100.pt")
    assert y["mark"]["file"]==r["final"]==sha(d/"step640.pt")
    assert x["cfg"]==y["cfg"]and x["tape"]==y["tape"][:110]and y["repeat"]==10
    assert y["cfg"]["course"]==proof(i,"three")[0]and y["cfg"]["code"]==origin.code()
    assert y["mark"]["model"]==r["model"]==y["tape"][-1]["model"]
    return y


def prepare(home,out,i,a,device="cuda",training=True):
    assert a in ARMS
    net,part,opt,lex,s,source=origin.prepare(home,out,i,"aligned",device,training)
    assert len(net.writer.base.layers)==12 and source["adjust"]==TRAIN
    layers=torch.nn.ModuleList(list(net.writer.base.layers)[-DEPTH[a]:-1])
    assert sum(p.numel()for p in layers.parameters())==(DEPTH[a]-1)*4097280
    assert all(not p.requires_grad for p in layers.parameters())
    layers.train(training).requires_grad_(training)
    part.writer.add_module("lower",layers)
    if training:
        opt.add_param_group(dict(params=list(layers.parameters()),lr=teach.RATES[-1]))
        groups=[p for g in opt.param_groups for p in g["params"]]
        assert len(groups)==len(set(map(id,groups)))==len(list(part.parameters()))
        assert set(map(id,groups))=={id(v)for v in net.parameters()if v.requires_grad}
    assert sum(v.numel()for v in part.parameters())==TOTAL[a]
    assert sum(v.numel()for v in net.parameters()if v.requires_grad)==TOTAL[a]*training
    assert sum(v.numel()for v in net.parameters())==source["total"]==52730115
    assert source==anchor(home,i)["cfg"]
    cfg=dict(source,arm=a,depth=DEPTH[a],parent_course=pin(source),code=code(),rates=list(teach.RATES),
             adjust=TOTAL[a],first=fingerprint(part.state_dict()),fixed=wire.flat(net.writer,part.writer),
             start_all=fingerprint(net.state_dict()),anchor=frozen(net,part))
    return net,part,opt,lex,s,cfg


def check(home,out,i):
    t=time.monotonic()
    guard(home,t)
    target=place(home,i,"three").parent/f"check{i}.json"
    target.parent.mkdir(exist_ok=True,parents=True)
    reference=read(origin.place(home,i,"aligned").parent/f"check{i}.json")["checks"]["aligned"]
    previous=anchor(home,i)
    assert reference["cfg"]==previous["cfg"]
    checks={}
    accel.enable()
    for a in ARMS:
        net,part,opt,lex,s,cfg=prepare(home,out,i,a)
        pack=teach.packet(i,1,lex,s,"cuda","aligned")
        value=compatibility(net,pack[0],pack[2])
        assert reference["raw"]==value
        entry=teach.step(net,part,opt,pack,1)
        assert all(p.grad is None for p in net.writer.goal.filter.parameters())
        assert entry["return_grad"]>0 and entry["weakest"]>0 and fingerprint(part.state_dict())!=cfg["first"]
        for k in ("cost","samples","prompt","terms","pieces","ordinary","marked","source"):
            assert entry[k]==reference["first"][k],k
        assert frozen(net,part)==cfg["anchor"]
        checks[a]=dict(cfg=cfg,raw=value,first=entry)
        del net,part,opt,lex,s,pack
        guard(home,t)
    assert checks["three"]["cfg"]["start_all"]==checks["twelve"]["cfg"]["start_all"]
    value=dict(checks=checks,engine=str(torch.__version__))
    if target.exists():assert read(target)==value
    else:save(target,value)
    print("LONGKEEL",i,"matched start, losses, future and lower gradients",round(time.monotonic()-t,2),flush=True)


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
        print("LONGKEEL",i,arm,phase,"already complete")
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
    paired=anchor(home,i)["tape"]
    begin=time.monotonic()
    temps=[guard(home,t)]
    for j in range(len(rows)+1,(110 if pilot else STEPS)+1):
        packet=teach.packet(i,j,lex,s,"cuda","aligned")
        entry=teach.step(net,part,opt,packet,j)
        for k in ("samples","pieces","marked","ticks","live","ordinary","lesson","plain","rehearsal"):
            assert entry[k]==paired[j-1][k],(j,k)
        if j==1:assert entry==check["checks"][arm]["first"]
        if j==1 or 100<=j<=110 or j==STEPS:
            entry.update(model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        rows.append(entry)
        if not j%40 or j in (1,100,110):
            temps.append(guard(home,t))
            print("LONGKEEL",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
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
    print("LONGKEEL",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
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
