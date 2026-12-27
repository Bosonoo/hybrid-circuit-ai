"""HEIRLOOM. Same Linked parent weights and exactly the same training pieces."""
from pathlib import Path
import sys,time,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playhouse_train as parent
import heirloom_teach as lab
from heirloom_teach import ARMS
from playhouse_train import (torch,nn,old,read,save,sha,digest,accel,wire,fingerprint,store,restore,STEPS,rows,
                             c,u,ctl,TRAIN,TOTAL,PORT,frozen)

ROOT="v2heirloom28b"


def code():
    return {**parent.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in ("heirloom_train","heirloom_teach")}}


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


def history(home,i):
    d=parent.place(home,i,"linked")
    proof,=[q for q in rows("writers","playhouse")if q["seed"]==i and q["arm"]=="linked"]
    file=d/"fit.json"
    assert sha(file)==proof["fit"]
    data=read(file)
    assert c.pin(data["cfg"])==proof["config"]and data["repeat"]==10
    lab.check_manifest(data["tape"],i,"linked")
    return data,proof


def prepare(home,out,i,arm,device="cuda",training=True):
    prior,proof=history(home,i)
    net,part,opt,lex,s,baseline=parent.prepare(home,out,i,"linked",device,training)
    assert baseline==prior["cfg"]and arm in ARMS
    if arm=="fixed":part.relay.requires_grad_(False)
    count=sum(v.numel()for v in part.relay.parameters())
    live=TRAIN-count*int(arm=="fixed")
    assert sum(w.numel()for w in net.parameters()if w.requires_grad)==live*training
    cfg=dict(baseline,arm=arm,adjust=live,code=code(),joint=proof["fit"],relay=count,teacher=fingerprint(net.relay.state_dict()),
             weight=lab.FACTOR*int(arm=="anchor"),temperature=lab.TEMP)
    return net,part,opt,lex,s,cfg


@torch.no_grad()
def check(home,out,i,arm):
    t=time.monotonic()
    guard(home,t)
    net,part,opt,lex,s,cfg=prepare(home,out,i,arm)
    with torch.enable_grad():accel.check()
    accel.enable()
    prior,proof=history(home,i)
    checked=read(parent.place(home,i,"linked").parent/f"check{i}.json")
    assert checked["cfg"]==dict(prior["cfg"],arm="named")
    assert checked["engine"]==str(torch.__version__)
    d=home/ROOT
    d.mkdir(exist_ok=True)
    # Verify the original first-batch writer parity fixture and the different
    # Linked training prompt on the actual starting model.
    x,(row,tick,req,y,g),obs,marker=lab.packet(i,1,lex,s,"cuda","named")
    p=lab.packet(i,1,lex,s,"cuda","linked")
    assert x.shape==p[0].shape and (x!=p[0]).any()
    assert torch.equal(y,p[1][-2])and torch.equal(g,p[1][-1])
    sig,mode,prime,current,enabled,begin=lab.apply_current(net,x,obs)
    assert enabled.sum()==len(tick)and enabled[row,tick].all()and torch.equal(begin[row,tick]-1,req)
    assert current.abs().max()>0. and not current[~enabled].any()
    raw,state,v=u.voltage(net.writer,x,current)
    assert torch.isfinite(raw).all()and torch.isfinite(v).all()
    # A later owner's words and their corresponding contacts cannot affect
    # the previous readings. Use the actual two course versions as twins.
    q,m,r,alternate,_,_=lab.apply_current(net,p[0],p[2])
    assert all(torch.equal(k[:,:3],h[:,:3]) for k,h in zip((sig,mode,prime),(q,m,r)))
    assert any(not torch.equal(k[:,3:],h[:,3:]) for k,h in zip((sig,mode,prime),(q,m,r)))
    double=u.voltage(net.writer,p[0],alternate)[0]
    same=x.eq(p[0]).long().cumprod(1).bool()&current.eq(alternate).all(-1).long().cumprod(1).bool()
    assert torch.equal(raw[same],double[same])and (raw[~same]!=double[~same]).any()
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
    assert checked["start"]==fingerprint(raw)and checked["clock"]==fingerprint(state)
    assert checked["memory"]==fingerprint(sig)
    teacher=copy.deepcopy(net.relay).eval().requires_grad_(False)
    assert fingerprint(teacher.state_dict())==cfg["teacher"]
    teacher_ptr={a.data_ptr()for a in teacher.parameters()}
    assert all(v.data_ptr()not in teacher_ptr for v in part.parameters())
    with torch.enable_grad():
        first=lab.step(net,part,opt,p,1,arm,teacher,True)
        after=lab.step(net,part,opt,lab.packet(i,2,lex,s,"cuda","linked"),2,arm,teacher)
    original=prior["tape"][0]
    assert all(first[k]==original[k]for k in ("ticks","samples","live","pieces","terms","prompt","source","precise"))
    assert first["match"]==0 and first["gap"]==first["old"]
    assert (fingerprint(net.relay.state_dict())==cfg["teacher"])==(arm=="fixed")
    assert after["match"]==0 if arm=="fixed"else after["match"]>0
    assert frozen(net,part)==cfg["anchor"]and fingerprint(teacher.state_dict())==cfg["teacher"]
    receipt=dict(cfg=cfg,engine=str(torch.__version__),base=proof["model"],initial=checked["start"],first=first,second=after)
    f=d/f"check{arm}{i}.json"
    if f.exists():assert read(f)==receipt
    else:save(f,receipt)
    print("HEIRLOOM",i,arm,cfg["adjust"],round(after["match"],7),guard(home,t),flush=True)


def fit(home,out,i,arm,phase):
    assert phase in ("pre","fit")
    t=time.monotonic()
    guard(home,t)
    d=place(home,i,arm)
    loc=d/(phase+".json")
    net,part,opt,lex,s,cfg=prepare(home,out,i,arm)
    check=read(d.parent/f"check{arm}{i}.json")
    assert check["cfg"]==cfg and check["engine"]==str(torch.__version__)
    teacher=copy.deepcopy(net.relay).eval().requires_grad_(False)
    assert fingerprint(teacher.state_dict())==cfg["teacher"]
    prior,_=history(home,i)
    if loc.exists():
        assert read(loc)["cfg"]==cfg
        print("HEIRLOOM",i,arm,phase,"already complete")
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
        entry=lab.step(net,part,opt,packet,j,arm,teacher,identity=j==1)
        assert all(entry[k]==prior["tape"][j-1][k]for k in ("ticks","samples","live","pieces","marked"))
        if j<=2:assert entry==check[("first","second")[j-1]]
        if j==1 or 100<=j<=110 or j==STEPS:
            entry.update(model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        rows.append(entry)
        if not j%40 or j in (1,100,110):
            temps.append(guard(home,t))
            print("HEIRLOOM",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
                  round(time.monotonic()-begin,1),temps[-1],flush=True)
        if j in (100,STEPS):mark=store(d,part,opt,cfg,rows)
        if not pilot and j==110:assert rows==earlier["tape"]
    if not pilot:lab.check_manifest(rows,i,"linked")
    assert (fingerprint(net.relay.state_dict())==cfg["teacher"])==(arm=="fixed")
    assert frozen(net,part)==cfg["anchor"]
    assert fingerprint(teacher.state_dict())==cfg["teacher"]
    seconds=time.monotonic()-begin
    upper=seconds*STEPS*1.25/110+180 if pilot else earlier["upper"]
    assert wire.flat(net.writer,part.writer)==cfg["fixed"]
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    temps.append(guard(home,t))
    save(loc,dict(cfg=cfg,tape=rows,mark=mark,upper=upper,seconds=seconds,total=time.monotonic()-t,
                  peak=torch.cuda.max_memory_allocated(),warm=max(temps),repeat=0 if pilot else 10))
    print("HEIRLOOM",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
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
    lab.check_manifest(rows,i,"linked")
    assert (fingerprint(net.relay.state_dict())==cfg["teacher"])==(arm=="fixed")
    assert wire.flat(net.writer,part.writer)==cfg["fixed"]
    assert frozen(net,part)==cfg["anchor"]
    return net,lex,s,dict(cfg=cfg,pre=sha(d/"pre.json"),fit=sha(d/"fit.json"),
                          model=whole["mark"]["model"],last=whole["mark"]["file"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    mode=sys.argv[3]
    for key in sys.argv[4:]:
        i,a=key.split("/")
        if mode=="check":check(home,out,int(i),a)
        else:fit(home,out,int(i),a,mode)
