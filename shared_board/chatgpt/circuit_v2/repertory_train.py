"""REPERTORY. Restore the whole learning state at each repeated course."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import longkeel_train as full
import playroom_train as last
from playroom_train import (torch,wire,fingerprint,read,save,sha,accel,store,restore,STEPS,PORT,old,
    DECK,COUNTS,validate,pin,frozen,rows,sites)
ROOT="v2repertory28"
ARMS=("last","full")
MAP={"last":("playroom","aligned"),"full":("longkeel","twelve")}
ACTIVE={"last":4734929,"full":49805009}


def code():
    return dict(parent=pin(full.code()),run=sha(Path(__file__)))


def parse(key):
    number,a,stage=key.split("/")
    i,b=int(number),int(stage)
    assert i in (1,2,3)and a in ARMS and 1<=b<=4
    return i,a,b


def parent(a):
    assert a in ARMS
    return last if a=="last"else full


def place(h,i,a,b):
    assert h.is_dir()and h.resolve()==h and not any((x/".git").exists()for x in (h,*h.parents))
    assert i in (1,2,3)and a in ARMS and 1<=b<=4
    if b==1:return parent(a).place(h,i,MAP[a][1])
    p=h/ROOT/(a+str(i))/str(b)
    assert p==p.resolve()
    return p


def guard(h,t,reserve=0):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30+reserve
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())+reserve<6*2**30
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    return old.status(h,t)


def snapshot(h,i,a,b,*,audit=True):
    d=place(h,i,a,b)
    p=parent(a);source,arm=MAP[a]
    y=read(d/"fit.json")
    x=read(d/"pre.json")
    assert x["cfg"]==y["cfg"]and y["repeat"]==10
    assert x["tape"]==y["tape"][:(110 if b==1 else 10)]
    assert y["mark"]["model"]==y["tape"][-1]["model"]and y["upper"]<=3600
    if audit:assert y["mark"]["file"]==sha(d/"step640.pt")
    c=y["cfg"]
    assert c["adjust"]==ACTIVE[a]and c["i"]==i
    p.check_manifest(y["tape"],i,arm)
    if b==1:
        r,=[v for v in rows("fits",source)if v["arm"]==arm and v["seed"]==i]
        assert c["code"]==p.code()and c["arm"]==arm and c["course"]==last.proof(i,"aligned")[0]
        assert r["model"]==y["mark"]["model"]and r["final"]==y["mark"]["file"]
        assert x["mark"]["file"]==r["checkpoint"]
        if audit:assert x["mark"]["file"]==sha(d/"step100.pt")
    else:
        prior=snapshot(h,i,a,b-1,audit=False)
        receipt=prior["mark"]
        assert c["code"]==code()and c["arm"]==a and c["cycle"]==b
        assert c["previous"]==receipt["file"]and c["first"]==receipt["model"]
        assert c["prior"]==pin(prior["cfg"])and c["course"]==prior["cfg"]["course"]
        assert c["anchor"]==prior["cfg"]["anchor"]and c["fixed"]==prior["cfg"]["fixed"]
        assert c["start_step"]==STEPS*(b-1)and c["origin_code"]==p.code()
    return y


def verify_model(net,part,cfg):
    assert sum(p.numel()for p in net.parameters())==52730115
    assert sum(p.numel()for p in part.parameters())==cfg["adjust"]
    assert frozen(net,part)==cfg["anchor"]
    assert wire.flat(net.writer,part.writer)==cfg["fixed"]


def prepare(h,out,i,a,b,training):
    p=parent(a)
    net,part,opt,lex,s,cfg=p.prepare(h,out,i,MAP[a][1],"cuda",training)
    start=snapshot(h,i,a,b)
    ref=start["cfg"]
    assert (ref if b==1 else snapshot(h,i,a,1,audit=False)["cfg"])==cfg
    tape=restore(place(h,i,a,b),part,ref,STEPS,opt if training else None)
    assert tape==start["tape"]
    verify_model(net,part,ref)
    if training:
        assert len(opt.param_groups)==(3 if a=="last"else 4)
        assert set(map(id,part.parameters()))=={id(p)for group in opt.param_groups for p in group["params"]}
        assert all(int(v["step"])==STEPS*b for v in opt.state.values())
    else:assert not any(q.requires_grad for q in net.parameters())
    return net,part,opt,lex,s,cfg,start


def fit(h,out,i,a,b,mode):
    assert b>1 and mode in ("pre","fit")
    pilot=mode=="pre"
    t=time.monotonic()
    d=place(h,i,a,b)
    d.mkdir(parents=True,exist_ok=True)
    loc=d/(mode+".json")
    if loc.exists():
        if not pilot:snapshot(h,i,a,b)
        assert read(loc)["cfg"]["code"]==code()
        return
    reserve=0 if pilot else ACTIVE[a]*12+16*2**20
    guard(h,t,reserve)
    p=parent(a)
    net,part,opt,lex,s,cfg,prev=prepare(h,out,i,a,b-1,True)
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
        event=p.teach.packet(i,j,lex,s,"cuda","aligned")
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
            print("REPERTORY",i,a,b,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
                  round(time.monotonic()-begin,1),temp[-1],flush=True)
    seconds=time.monotonic()-begin
    verify_model(net,part,cfg)
    if not pilot:
        p.check_manifest(records,i,MAP[a][1])
        guard(h,t,reserve)
        mark=store(d,part,opt,cfg,records)
    else:mark=None
    temp.append(guard(h,t))
    save(loc,dict(cfg=cfg,tape=records,mark=mark,upper=upper,seconds=seconds,total=time.monotonic()-t,
        peak=torch.cuda.max_memory_allocated(),warm=max(temp),repeat=0 if pilot else 10))
    print("REPERTORY",i,a,b,mode,round(seconds,1),max(temp),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for k in sys.argv[4:]:
        fit(Path(sys.argv[1]),Path(sys.argv[2]),*parse(k),sys.argv[3])
