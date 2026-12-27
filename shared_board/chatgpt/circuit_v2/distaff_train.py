"""DISTAFF. Start with identically taught purpose evidence, vary only how long it is applied."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import canticle_teach as lab
import bobbin_train as parent
from bobbin_train import (old,read,save,sha,digest,accel,wire,fingerprint,store,restore,to_host,
                          STEPS)
from canticle_teach import torch,nn,u,c,ctl,PINS,p
from distaff_cell import ARMS
import canticle_train as pilot
import distaff_cell as dc
import distaff_prepare as learn
from patchwork_teach import F,N,SLOTS,RATE,LOSS,learn_floor
from loom_counts import rows
import math
TOTAL=parent.TOTAL+dc.NEW+dc.SENSORY
TRAIN=parent.TRAIN+dc.NEW

ROOT=learn.ROOT
PORT="focus"


def code():
    return {**pilot.code(),**learn.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                ("distaff_train","distaff_sense")}}


def place(home,i,arm):
    assert home==home.resolve()and home.is_dir()and not any((x/".git").exists()for x in (home,*home.parents))
    assert i in (1,2,3) and arm in ARMS
    p=home/ROOT/(arm+str(i))
    assert p==p.resolve()
    return p


def guard(home,begin):
    assert time.monotonic()-begin<3600
    d=home/ROOT
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())<1220*2**20
    return old.status(home,begin)


def prepare(home,out,i,arm,device="cuda",training=True):
    assert arm in ARMS and p.held(i)==PINS[i-1][0]
    controls=list(rows("admission","distaff"))
    assert [v["seed"] for v in controls if v["sufficient"]]==[1,2,3]
    net,part,opt,lex,s,base=pilot.prepare(home,out,i,"linked",device,training)
    source,meta=learn.restore(home,i,s,device)
    proof,=[v for v in rows("preparation","distaff")if v["seed"]==i]
    assert proof["model"]==fingerprint(source.state_dict()) and proof["final"]==meta["mark"]["file"]
    torch.manual_seed(81079+i)
    wire_out=dc.Contribute().to(device).train(training).requires_grad_(training)
    part["wire"]=wire_out
    net["inlet"]=dc.Blend(net.inlet,source,wire_out)
    if training:opt.add_param_group(dict(params=wire_out.parameters(),lr=RATE[-1]))
    assert sum(q.numel()for q in net.parameters())==TOTAL==52692637
    assert sum(q.numel()for q in part.parameters())==TRAIN==4726939
    assert sum(q.numel()for q in net.parameters()if q.requires_grad)==TRAIN*training
    cfg=dict(base,arm=arm,code=code(),first=fingerprint(part.state_dict()),
             total=TOTAL,adjust=TRAIN,rates=[*base["rates"],RATE[-1]],
             aligned=base["first"],sense=proof["model"],prepared=c.pin(meta),program=proof["program"])
    return net,part,opt,lex,s,cfg


def step(net,part,opt,packet,j,arm,identity=False):
    x,(row,t,request,y,g),info,targets,marker=packet
    for group,best in zip(opt.param_groups,(*RATE,RATE[-1],RATE[-1]),strict=True):
        group["lr"]=best*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/ctl.STEPS))
    opt.zero_grad(set_to_none=True)
    sig,m,other=learn_floor(net.floor,info,targets)
    plain,both,hint,weight=net.inlet.fields(sig.flatten(0,1),info,PORT)
    assert not hint.requires_grad and not weight.requires_grad
    shape=(len(x),SLOTS,640)
    electrical,enabled,begin=dc.current(x,plain.reshape(shape),both.reshape(shape),arm,u.emit)
    # Check the mask against the independent formatter only after making it.
    assert enabled.sum()==len(t) and enabled[row,t].all()
    assert torch.equal(begin[row,t]-1,request)
    if identity:
        with torch.no_grad():
            r=net.writer(x[:2,:50])
            check=u.voltage(net.writer,x[:2,:50],electrical[:2,:50])
            assert torch.equal(r[0],check[0])
            assert all(torch.equal(a,b)for p,q in zip(r[1],check[1],strict=True)
                       for a,b in zip(p,q,strict=True))
    with torch.autocast("cuda",dtype=torch.bfloat16):
        original,_,v=u.voltage(net.writer,x,electrical)
    raw=original[row,t].float()
    scores,choice=net.relay(v[row,t],raw,x[row,t],sig[row,request],m[row,request],True)
    parts=[g==0,g==1,g>=2]
    obj=F.cross_entropy(scores,y,reduction="none")
    teach=F.cross_entropy(choice,g,reduction="none")
    main=sum(obj[p].mean()for p in parts)/3
    branch=sum(teach[p].mean()for p in parts)/3
    items=(main,F.cross_entropy(raw,y),branch,*other)
    loss=sum(value*weight for value,weight in zip(items,LOSS,strict=True))
    assert torch.isfinite(loss)and torch.isfinite(scores).all()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if identity:
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert all(sum(float(p.grad.abs().sum())for p in block.parameters()if p.grad is not None)>0
                   for block in (part.writer.goal,part.writer.trace,part.writer.tail,part.floor,part.relay,part.inlet.send,part.wire))
    if j==2:
        assert torch.isfinite(part.inlet.entry.weight.grad).all()
        assert torch.isfinite(part.inlet.send.weight.grad).all()
        assert min(float(p.grad.abs().sum())for p in part.inlet.parameters())>0
    opt.step()
    matches=scores.argmax(1)==y
    return dict(j=j,samples=marker,ticks=x.numel(),live=int((x!=0).sum())+N,
           pieces=len(y),marked=int(parts[-1].sum()),cost=float(loss.detach()),grad=float(norm),
           terms=[float(a.detach())for a in items],prompt=int(matches.sum()),
           precise=int(matches[parts[-1]].sum()),source=int((choice.argmax(1)==g).sum()))


def check(home,out,i):
    t=time.monotonic()
    guard(home,t)
    net,part,opt,lex,s,cfg=prepare(home,out,i,ARMS[0])
    accel.check()
    accel.enable()
    d=home/ROOT
    d.mkdir(exist_ok=True)
    x,idx,obs,teacher,marker=lab.packet(i,1,lex,s,"cuda","linked")
    a,tick,req,y,g=idx
    with torch.no_grad():
        sig,mode,loss=lab.learn_floor(net.floor,obs,teacher)
        raw,state,v=u.base.voltage(net.writer,x)
        neutral,both,hidden,level=net.inlet.fields(sig.flatten(0,1),obs,PORT)
        assert torch.equal(neutral,both)
        assert not hidden.requires_grad and not level.requires_grad
        assert torch.equal(neutral,part.inlet(sig.flatten(0,1),obs,PORT))
        for path in u.ARMS:
            projection=net.inlet(sig.flatten(0,1),obs,path).reshape(len(x),lab.SLOTS,640)
            assert not projection.any()
            z,active,begin=u.emit(x,projection)
            assert active.sum()==len(tick)and active[a,tick].all()and torch.equal(begin[a,tick]-1,req)
            out,memory,p=u.voltage(net.writer,x,z)
            assert torch.equal(raw,out) and torch.equal(p,v)
            assert all(torch.equal(k,h)for r,s2 in zip(memory,state,strict=True)for k,h in zip(r,s2,strict=True))
        # Changing a later contact cannot change words or state before its reply starts.
        signal=torch.rand_like(projection)*2.-1.
        alt=signal.clone()
        alt[:,2:]=0.
        first=u.voltage(net.writer,x,u.emit(x,signal)[0])[0]
        second=u.voltage(net.writer,x,u.emit(x,alt)[0])[0]
        assert torch.equal(first[begin<3],second[begin<3])
        assert (first[begin==3]!=second[begin==3]).any()
        assert torch.isfinite(first).all()and torch.isfinite(second).all()
        assert torch.equal(raw,net.writer(x)[0])
        ref=dict(i=i,cfg=cfg,start=fingerprint(raw),early=fingerprint(v),last=fingerprint(sig),
                 clock=fingerprint(state),prefix=fingerprint(first),engine=str(torch.__version__))
    f=d/f"check{i}.json"
    if f.exists():assert read(f)==ref
    else:save(f,ref)
    print("DISTAFF",i,"check",TOTAL,TRAIN,ref["start"][:16],guard(home,t),flush=True)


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
        print("DISTAFF",i,arm,phase,"already complete")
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
        packet=lab.packet(i,j,lex,s,"cuda","linked")
        entry=step(net,part,opt,packet,j,arm,identity=j==1)
        if j==1 or 100<=j<=110 or j==STEPS:
            entry.update(model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        rows.append(entry)
        if not j%40 or j in (1,100,110):
            temps.append(guard(home,t))
            print("DISTAFF",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
                  round(time.monotonic()-begin,1),temps[-1],flush=True)
        if j in (100,STEPS):mark=store(d,part,opt,cfg,rows)
        if not pilot and j==110:assert rows==earlier["tape"]
    assert fingerprint(net.inlet.purpose.state_dict())==cfg["sense"]
    if not pilot:lab.check_manifest(rows,i,"linked")
    seconds=time.monotonic()-begin
    upper=seconds*STEPS*1.25/110+180 if pilot else earlier["upper"]
    assert wire.flat(net.writer,part.writer)==cfg["fixed"]
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    temps.append(guard(home,t))
    save(loc,dict(cfg=cfg,tape=rows,mark=mark,upper=upper,seconds=seconds,total=time.monotonic()-t,
                  peak=torch.cuda.max_memory_allocated(),warm=max(temps),repeat=0 if pilot else 10))
    print("DISTAFF",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
          "peak MiB",torch.cuda.max_memory_allocated()//2**20,"warm",max(temps),flush=True)
    assert upper<=3600


def ready(home,out,i,arm,device="cuda"):
    d=place(home,i,arm)
    early,whole=(read(d/f"{p}.json")for p in ("pre","fit"))
    assert early["tape"]==whole["tape"][:110]and whole["repeat"]==10
    net,part,_,lex,s,cfg=prepare(home,out,i,arm,device,False)
    assert cfg==early["cfg"]==whole["cfg"]and whole["upper"]<=3600
    rows=restore(d,part,cfg,STEPS)
    assert rows==whole["tape"]and fingerprint(net.inlet.purpose.state_dict())==cfg["sense"]
    lab.check_manifest(rows,i,"linked")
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
