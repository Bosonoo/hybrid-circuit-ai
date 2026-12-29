"""FORESTAGE. One controlled change from LONGKEEL Twelve. Preserve the original reference."""
from pathlib import Path
import sys,time,shutil,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import longkeel_train as base
from longkeel_train import (torch,wire,fingerprint,read,save,sha,accel,store,restore,STEPS,PORT,
                             old,pin,compatibility,frozen,rows,teach)
import forestage_cases as sites
import forestage_trials as trial
import forestage_plan,forestage_tales
from playroom_cases import N,SLOTS,c

ROOT="v2forestage29"
ARMS=("compact","broad")
FRESH="0f758afed4a7c6d9d5b0ce740a3179ae811845c3d497c52bf6fff9307b519e1c"
DECK=(
    "efd9c137e76d5f07fdb1c3e357b32eb773f0ac8679f242e51b8029db1c500a5a",
    "20d74b656bf94bd202bf5cd0cfac7aac33375b545efd40ef3b0f75f683e45f49",
    "c41579fa0a85bf7329167987f786f54f855b40699d57bfc6df134074157fd585",
)


def code():
    modules=(sites,trial,forestage_plan,forestage_tales)
    return dict(previous=pin(base.code()),modules=pin({k.__name__:sha(Path(k.__file__))for k in modules}),
                fit=sha(Path(__file__)))


def proof(i,a):
    assert a in ARMS
    compact=base.proof(i,"twelve")
    return compact if a=="compact"else(DECK[i-1],*compact[1:])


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
    d=base.place(home,i,"twelve")
    x,y=[read(d/(v+".json"))for v in ("pre","fit")]
    r,=[v for v in rows("fits","longkeel")if v["arm"]=="twelve"and v["seed"]==i]
    assert x["mark"]["file"]==r["checkpoint"]==sha(d/"step100.pt")
    assert y["mark"]["file"]==r["final"]==sha(d/"step640.pt")
    assert x["cfg"]==y["cfg"]and x["tape"]==y["tape"][:110]and y["repeat"]==10
    assert y["cfg"]["course"]==proof(i,"compact")[0]and y["cfg"]["code"]==base.code()
    assert y["mark"]["model"]==r["model"]==y["tape"][-1]["model"]
    check_manifest(y["tape"],i,"compact")
    return y


def prepare(home,out,i,a,device="cuda",training=True):
    net,part,opt,lex,s,ref=base.prepare(home,out,i,"twelve",device,training)
    assert ref==anchor(home,i)["cfg"]and ref["adjust"]==49805009 and ref["total"]==52730115
    assert ref["depth"]==12 and a=="broad"
    cfg=dict(ref,arm=a,compact_config=pin(ref),code=code(),practice=list(proof(i,a)),course=proof(i,a)[0],
             allocation=sites.SEALS[i-1],extra=FRESH)
    return net,part,opt,lex,s,cfg


def packet(i,j,lex,s,device,arm):
    assert arm in ARMS
    batch,rows,size=sites.training(i,j,lex,arm)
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
    return x,(a,b,t,y[a,b],g[a,b]),info,marker,"aligned"



def check(home,out,i):
    t=time.monotonic()
    guard(home,t)
    target=place(home,i,"broad").parent/f"check{i}.json"
    target.parent.mkdir(exist_ok=True,parents=True)
    assert trial.check(i)==FRESH
    ref=read(base.place(home,i,"twelve").parent/f"check{i}.json")
    record=ref["checks"]["twelve"]
    assert ref["engine"]==str(torch.__version__)
    a="broad"
    accel.enable()
    net,part,opt,lex,s,cfg=prepare(home,out,i,a)
    assert record["cfg"]==anchor(home,i)["cfg"]and pin(record["cfg"])==cfg["compact_config"]
    assert sites.audit(i,lex)==[proof(i,a)for a in ARMS]
    pack=packet(i,1,lex,s,"cuda",a)
    assert 1 not in sites.plan(i)
    assert record["raw"]==compatibility(net,pack[0],pack[2])
    entry=teach.step(net,part,opt,pack,1)
    assert all(p.grad is None for p in net.writer.goal.filter.parameters())
    assert entry==record["first"] and entry["weakest"]>0 and entry["return_grad"]>0
    first=anchor(home,i)["tape"][0]
    assert fingerprint(part.state_dict())==first["model"]!=cfg["first"]
    assert fingerprint(opt.state_dict())==first["optim"]
    assert frozen(net,part)==cfg["anchor"]
    guard(home,t)
    value=dict(checks={a:dict(cfg=cfg,raw=record["raw"],first=entry)},engine=str(torch.__version__))
    if target.exists():assert read(target)==value
    else:save(target,value)
    print("FORESTAGE",i,"course exposure and first full update matched",round(time.monotonic()-t,2),flush=True)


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
        print("FORESTAGE",i,arm,phase,"already complete")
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
        pack=packet(i,j,lex,s,"cuda",arm)
        entry=teach.step(net,part,opt,pack,j)
        for k in ("ticks","marked","lesson","plain","rehearsal"):
            assert entry[k]==paired[j-1][k],(j,k)
        if j not in sites.plan(i):
            for k in ("samples","pieces","live","ordinary"):assert entry[k]==paired[j-1][k]
        if j==1:assert entry==check["checks"][arm]["first"]
        if j==1 or 100<=j<=110 or j==STEPS:
            entry.update(model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
        rows.append(entry)
        if not j%40 or j in (1,100,110):
            temps.append(guard(home,t))
            print("FORESTAGE",i,arm,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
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
    print("FORESTAGE",i,arm,phase,"seconds",round(seconds,2),"upper",round(upper),
          "peak MiB",torch.cuda.max_memory_allocated()//2**20,"warm",max(temps),flush=True)
    assert upper<=3600


def ready(home,out,i,arm,device="cuda"):
    if arm=="compact":return base.ready(home,out,i,"twelve",device)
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
