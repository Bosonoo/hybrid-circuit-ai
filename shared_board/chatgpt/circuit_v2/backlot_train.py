"""BACKLOT. Continue Broad through the same cycles as REPERTORY Full."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forestage_train as first
import repertory_train as compact
from repertory_train import (wire,read,save,pin,sha,torch,accel,STEPS,PORT,store,restore,
                             fingerprint,verify_model,old,rows)
ARMS=first.ARMS
ROOT="v2backlot29"
ACTIVE=49805009


def code():
    return dict(previous=pin(first.code()),reference=pin(compact.code()),train=sha(Path(__file__)))


def place(h,i,b):
    assert h.resolve()==h and h.is_dir()and i in (1,2,3)and b in (1,2,3,4)
    assert not any((q/".git").exists()for q in (h,*h.parents))
    d=first.place(h,i,"broad")if b==1 else h/ROOT/str(i)/str(b)
    assert d.resolve()==d
    return d


def guard(h,t,reserve=0):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30+reserve
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())+reserve<6*2**30
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    return old.status(h,t)


def snapshot(h,i,b,*,audit=True):
    d=place(h,i,b)
    v=read(d/"fit.json")
    x=read(d/"pre.json")
    c=v["cfg"]
    assert c==x["cfg"]and c["adjust"]==ACTIVE and c["i"]==i and c["arm"]=="broad"
    assert x["tape"]==v["tape"][:(110 if b==1 else 10)]
    assert v["repeat"]==10 and v["upper"]<=3600 and v["mark"]["model"]==v["tape"][-1]["model"]
    first.check_manifest(v["tape"],i,"broad")
    assert c["course"]==first.proof(i,"broad")[0]
    if audit:assert sha(d/"step640.pt")==v["mark"]["file"]
    if b==1:
        r,=[q for q in rows("fits","forestage")if q["seed"]==i and q["arm"]=="broad"]
        assert c["code"]==first.code() and r["final"]==v["mark"]["file"]and r["model"]==v["mark"]["model"]
        assert x["mark"]["file"]==r["checkpoint"]
        if audit:assert sha(d/"step100.pt")==r["checkpoint"]
    else:
        prior=snapshot(h,i,b-1,audit=False)
        assert c["code"]==code()and c["cycle"]==b and c["origin_code"]==first.code()
        assert c["first"]==prior["mark"]["model"]and c["previous"]==prior["mark"]["file"]
        assert c["prior"]==pin(prior["cfg"])and c["start_step"]==STEPS*(b-1)
        assert all(c[k]==prior["cfg"][k]for k in ("anchor","fixed","course","selector","allocation"))
    return v


def exposure(i,reference,experimental):
    a=reference["tape"];b=experimental["tape"]
    first.check_manifest(a,i,"compact")
    first.check_manifest(b,i,"broad")
    assert len(a)==len(b)==STEPS
    assert all(x[k]==y[k]for x,y in zip(a,b,strict=True)for k in ("ticks","marked","lesson","plain","rehearsal"))
    for k in ("ticks","live","pieces","ordinary"):
        assert sum(x[k]for x in a)==sum(x[k]for x in b)
    assert all(reference["cfg"][k]==experimental["cfg"][k]for k in
               ("anchor","fixed","adjust","total","reader","depth","selector","origin"))
    assert reference["cfg"]["course"]!=experimental["cfg"]["course"]


def prepare(h,out,i,b,training):
    net,part,opt,lex,s,cfg=first.prepare(h,out,i,"broad","cuda",training)
    start=snapshot(h,i,b)
    assert (snapshot(h,i,1,audit=False)["cfg"]if b>1 else start["cfg"])==cfg
    ref=start["cfg"]
    steps=restore(place(h,i,b),part,ref,STEPS,opt if training else None)
    assert steps==start["tape"]
    verify_model(net,part,ref)
    if training:
        assert len(opt.param_groups)==4
        assert set(map(id,part.parameters()))=={id(p)for g in opt.param_groups for p in g["params"]}
        assert all(int(v["step"])==STEPS*b for v in opt.state.values())
    else:assert not any(p.requires_grad for p in net.parameters())
    return net,part,opt,lex,s,cfg,start


def fit(h,out,i,b,mode):
    a="broad"
    assert b>1 and mode in ("pre","fit")
    pilot=mode=="pre"
    t=time.monotonic()
    d=place(h,i,b)
    d.mkdir(parents=True,exist_ok=True)
    loc=d/(mode+".json")
    if loc.exists():
        if not pilot:snapshot(h,i,b)
        assert read(loc)["cfg"]["code"]==code()
        return
    reserve=0 if pilot else ACTIVE*12+16*2**20
    guard(h,t,reserve)
    p=first
    net,part,opt,lex,s,cfg,prev=prepare(h,out,i,b-1,True)
    upper=prev["total"]*1.25+180
    assert 180<upper<=3600
    cfg=dict(cfg,arm=a,cycle=b,start_step=STEPS*(b-1),first=prev["mark"]["model"],
        origin_code=cfg["code"],code=code(),previous=prev["mark"]["file"],prior=pin(prev["cfg"]))
    if not pilot:
        ten=read(d/"pre.json")
        assert ten["cfg"]==cfg and ten["upper"]==upper
    accel.enable()
    records=[]
    temp=[guard(h,t,reserve)]
    begin=time.monotonic()
    for j in range(1,(10 if pilot else STEPS)+1):
        event=p.packet(i,j,lex,s,"cuda","broad")
        entry=p.teach.step(net,part,opt,event,j)
        for k in ("samples","pieces","marked","ticks","live","ordinary","lesson","plain","rehearsal"):
            assert entry[k]==prev["tape"][j-1][k],(j,k)
        if j<=10 or j==STEPS:
            grads=fingerprint({k:q.grad for k,q in part.named_parameters()if q.grad is not None})
            if "gradients"in entry:assert entry["gradients"]==grads
            entry.update(gradients=grads,model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
            assert all(int(v["step"])==STEPS*(b-1)+j for v in opt.state.values())
        records.append(entry)
        if not pilot and j==10:assert records==ten["tape"]
        if j in (1,10)or j%40==0:
            temp.append(guard(h,t,reserve))
            print("BACKLOT",i,a,b,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
                  round(time.monotonic()-begin,1),temp[-1],flush=True)
    seconds=time.monotonic()-begin
    verify_model(net,part,cfg)
    if not pilot:
        p.check_manifest(records,i,"broad")
        guard(h,t,reserve)
        mark=store(d,part,opt,cfg,records)
    else:mark=None
    temp.append(guard(h,t))
    save(loc,dict(cfg=cfg,tape=records,mark=mark,upper=upper,seconds=seconds,total=time.monotonic()-t,
        peak=torch.cuda.max_memory_allocated(),warm=max(temp),repeat=0 if pilot else 10))
    print("BACKLOT",i,a,b,mode,round(seconds,1),max(temp),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for k in sys.argv[4:]:
        i,b=map(int,k.split("/"))
        fit(Path(sys.argv[1]),Path(sys.argv[2]),i,b,sys.argv[3])
