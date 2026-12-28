"""LEADOFF. Move the existing incident to the beginning of the practice reply."""
import itertools,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import leadoff_cases as q
import overture_train as parent
from leadoff_cases import ARMS,DEPTH,N,SLOTS,pin,c,targets
from overture_train import (lab,read,save,sha,accel,wire,fingerprint,store,restore,STEPS,
                            aux,torch,TOTAL,TRAIN,PORT,old,rows,frozen)
ROOT="v2leadoff28"
PINS=(
    ("0ad6e5dc6e363e441a0eb16843a2b6d4f515c9ad659827f4cb295bf5731caf1e",
     "cafbdc531a432b2ed984af8af90bac1971d3d8bf4bd7ec63d66ad6939210e10f"),
    ("cb06a11a131c5f4ac00e3df76f9d9749a49a8cf20ed210c1e092a0511a5f077b",
     "58c34dfb1aa56246b4653e4d8a6c64ede0359dc31af90f347aa706019fe60ace"),
    ("bf5c456b35e7631d10c0fc92b10e1275e6f5ba018ba0f779f5ce5aba484d1171",
     "f83aed035d57e46856c0b132e916462a3a9240afa260a8ab548cec91e8082be3"),
)


def code():
    return {**parent.code(),**{k:sha(Path(__file__).with_name(k+".py"))
                     for k in ("leadoff_train","leadoff_cases")}}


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
    assert arm in ARMS
    net,part,opt,lex,s,source=parent.prepare(home,out,i,"contrast",device,training)
    old=read(parent.place(home,i,"contrast")/"fit.json")
    assert old["cfg"]==source and old["repeat"]==10
    ref,=[r for r in rows("fits","overture")if r["seed"]==i and r["arm"]=="contrast"]
    assert ref["model"]==old["mark"]["model"]and ref["start"]==source["first"]
    cfg=dict(source,arm=arm,code=code(),reference=pin(source),exchange=list(PINS[i-1]),
             sites=PINS[i-1][1],control=ref["model"])
    return net,part,opt,lex,s,cfg


def packet(i,j,lex,s,device,arm):
    batch,rows,size=q.training(i,j,lex,arm)
    assert len(rows)==len(batch)==N and all(1<=len(v)<=SLOTS for v in batch)
    def grid(j,pad):
        return torch.tensor([x[j]+[pad]*(size-len(x[j]))for x in rows],device=device,dtype=torch.long)
    x,y,g,links=(grid(k,pad)for k,pad in enumerate((0,-100,-100,0)))
    owners=list(itertools.chain.from_iterable([list(row)+[None]*(SLOTS-len(row))for row in batch]))
    seen=s.lines([req[0]if req else "Blank."for req in owners])
    info=tuple(z.to(device)for z in seen)
    a,b=torch.where(y!=-100)
    t=links[a,b]
    assert (t<SLOTS).all()
    marker=[c.pin(batch)]+[c.pin(v)for v in rows]
    return x,(a,b,t,y[a,b],g[a,b]),info,marker


def check_manifest(records,i,arm):
    assert arm in ARMS and len(records)==STEPS
    assert q.manifest(records)==list(PINS[i-1])
    assert sum(r["choices"]for r in records)==960


def indices(packet,j):
    x,(row,t,req,y,g),_,_=packet
    matrix=torch.stack((row,x[row,t],y,g,req),1).tolist()
    rows=[[]for _ in range(2+2*(j%2))]
    for i,*z in matrix:
        if i>=len(rows):break
        rows[i].append(z)
    return targets(rows,j)


def learn(net,part,opt,data,j):
    pairs=indices(data,j)
    assert len(pairs)==1+j%2 and all(k in (0,1)for _,_,k in pairs)
    with lab.routed(net,"slow"):
        entry=aux.update(net,part,opt,data,j,"contrast",pairs)
    norm=net.returning.weight.grad.norm()
    assert torch.isfinite(norm)and float(norm)>0.
    entry.update(return_grad=float(norm),return_norm=float(net.returning.weight.norm().detach()))
    return entry


@torch.no_grad()
def check(home,out,i):
    earlier=parent.place(home,i,"contrast").parent/f"check{i}.json"
    expected=sha(earlier)
    start=time.monotonic()
    guard(home,start)
    parent.check(home,out,i)
    assert sha(earlier)==expected
    net,part,_,lex,s,cfg=prepare(home,out,i,"lead")
    first=packet(i,1,lex,s,"cuda","lead")
    x,(row,t,req,y,g),obs,marker=first
    _,_,old_obs,_=lab.packet(i,1,lex,s,"cuda","slow")
    assert all(torch.equal(a,b)for a,b in zip(obs,old_obs,strict=True))
    pairs=indices(first,1)
    assert len(pairs)==2
    scores,mode,prime,current,enabled,begin=lab.apply_current(net,x,obs)
    raw,state,v=parent.baseline.u.voltage(net.writer,x,current)
    with lab.routed(net,"slow"):
        a,b,c0=parent.baseline.u.voltage(net.writer,x,current)
    assert torch.equal(raw,a)and torch.equal(v,c0)
    assert fingerprint(lab.inherited(state))==fingerprint(lab.inherited(b))
    assert fingerprint(part.state_dict())==cfg["first"]and not net.returning.weight.any()
    assert enabled.sum()==len(y)and enabled[row,t].all()
    # Every replacement is past its request. Alter a single future teacher piece.
    change=x.clone()
    pos=int(t[pairs[0][0]])+1
    value=change[0,pos].item()
    assert value==int(y[pairs[0][0]])>=8
    change[0,pos]=y[pairs[0][1]]
    assert change[0,pos]!=value
    with lab.routed(net,"slow"):
        again,_,_=parent.baseline.u.voltage(net.writer,change,current)
    assert torch.equal(again[0,:pos],a[0,:pos])
    location=home/ROOT
    location.mkdir(exist_ok=True)
    target=location/f"check{i}.json"
    checks=dict(cfg=cfg,parent=expected,engine=str(torch.__version__),pairs=pin(pairs),
                samples=marker,early=pos,preview=fingerprint(raw),current=fingerprint(scores))
    if target.exists():assert read(target)==checks
    else:save(target,checks)
    print("LEADOFF",i,"verified",len(pairs),pos,guard(home,start),flush=True)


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
        print("LEADOFF",i,arm,phase,"already complete")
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
        data=packet(i,j,lex,s,"cuda",arm)
        entry=learn(net,part,opt,data,j)
        if j==1:
            assert entry["indexes"]==check["pairs"]and entry["samples"]==check["samples"]
        if j==1 or 100<=j<=110 or j==STEPS:
            entry.update(model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        rows.append(entry)
        if not j%40 or j in (1,100,110):
            temps.append(guard(home,t))
            print("LEADOFF",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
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
    print("LEADOFF",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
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
