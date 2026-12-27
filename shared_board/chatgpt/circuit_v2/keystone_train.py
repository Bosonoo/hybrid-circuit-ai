"""KEYSTONE. Paired writers with one training sentence moved."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keystone_teach as lab
import bobbin_train as parent
from bobbin_train import (old,read,save,sha,digest,accel,wire,fingerprint,store,restore,to_host,
                          TOTAL,TRAIN,STEPS)
from keystone_teach import torch,nn,u,c,ctl,PINS,p,PRIOR
from keystone_cases import ARMS,DEPTH

ROOT="v2keystone27"
PORT="focus"


def code():
    return dict(**parent.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
        ("patchwork_lines","patchwork_cases","patchwork_teach",
         "quarry_tales","quarry_cases","quarry_teach","keystone_cases","keystone_teach","keystone_train")})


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


def prepare(home,out,i,arm,device="cuda",training=True):
    assert arm in ARMS and c.pin(p.test(i))==PRIOR[i-1][0]
    net,part,opt,lex,s,base=parent.prepare(home,out,i,PORT,device,training)
    cfg=dict(base,arm=arm,code=code(),port=PORT,exchange=list(PINS[i-1]))
    return net,part,opt,lex,s,cfg


def check(home,out,i):
    t=time.monotonic()
    guard(home,t)
    net,part,opt,lex,s,cfg=prepare(home,out,i,ARMS[0])
    accel.check()
    accel.enable()
    d=home/ROOT
    d.mkdir(exist_ok=True)
    x,idx,obs,teacher,marker=lab.packet(i,1,lex,s,"cuda",ARMS[0])
    a,tick,req,y,g=idx
    with torch.no_grad():
        sig,mode,loss=lab.learn_floor(net.floor,obs,teacher)
        raw,state,v=u.base.voltage(net.writer,x)
        for depth in (12,3):
            path=PORT
            projection=net.inlet(sig.flatten(0,1),obs,path).reshape(len(x),lab.SLOTS,640)
            assert not projection.any()
            z,active,begin=u.emit(x,projection)
            assert active.sum()==len(tick)and active[a,tick].all()and torch.equal(begin[a,tick]-1,req)
            out,memory,p=lab.voltage(net.writer,x,z,depth)
            assert torch.equal(raw,out) and torch.equal(p,v)
            assert all(torch.equal(k,h)for r,s2 in zip(memory,state,strict=True)for k,h in zip(r,s2,strict=True))
        # Changing a later contact cannot change words or state before its reply starts.
        signal=torch.rand_like(projection)*2.-1.
        alt=signal.clone()
        alt[:,2:]=0.
        tested=[]
        for depth in (12,3):
            first=lab.voltage(net.writer,x,u.emit(x,signal)[0],depth)[0]
            second=lab.voltage(net.writer,x,u.emit(x,alt)[0],depth)[0]
            assert torch.equal(first[begin<3],second[begin<3])
            assert (first[begin==3]!=second[begin==3]).any()
            assert torch.isfinite(first).all()and torch.isfinite(second).all()
            assert torch.equal(raw,net.writer(x)[0])
            tested.append(fingerprint(first))
        assert tested[0]!=tested[1]
        ref=dict(i=i,cfg=cfg,start=fingerprint(raw),early=fingerprint(v),last=fingerprint(sig),
                 clock=fingerprint(state),prefix=tested,engine=str(torch.__version__))
    f=d/f"check{i}.json"
    if f.exists():assert read(f)==ref
    else:save(f,ref)
    print("KEYSTONE",i,"check",TOTAL,TRAIN,ref["start"][:16],guard(home,t),flush=True)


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
        print("KEYSTONE",i,arm,phase,"already complete")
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
        entry=lab.step(net,part,opt,packet,j,PORT,DEPTH[arm],identity=j==1)
        if j==1 or 100<=j<=110 or j==STEPS:
            entry.update(model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        rows.append(entry)
        if not j%40 or j in (1,100,110):
            temps.append(guard(home,t))
            print("KEYSTONE",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
                  round(time.monotonic()-begin,1),temps[-1],flush=True)
        if j in (100,STEPS):mark=store(d,part,opt,cfg,rows)
        if not pilot and j==110:assert rows==earlier["tape"]
    if not pilot:lab.check_manifest(rows,i,arm)
    seconds=time.monotonic()-begin
    upper=seconds*STEPS*1.25/110+180 if pilot else earlier["upper"]
    assert wire.flat(net.writer,part.writer)==cfg["fixed"]
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    temps.append(guard(home,t))
    save(loc,dict(cfg=cfg,tape=rows,mark=mark,upper=upper,seconds=seconds,total=time.monotonic()-t,
                  peak=torch.cuda.max_memory_allocated(),warm=max(temps),repeat=0 if pilot else 10))
    print("KEYSTONE",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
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
