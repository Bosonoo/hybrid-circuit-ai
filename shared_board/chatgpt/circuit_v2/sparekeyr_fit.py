"""SPAREKEYR. Matched question words, distinct boundary, fixed stored edges."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tailgate_fit as previous
from tailgate_fit import (old,cases,fit,run,c,cell,torch,read,sha,save,pin,fingerprint,snapshot,checkpoint,
                          F,STEPS,untouched,measure,optimise,DECK,Gate)
import sparekeyr_cases as lessons

ROOT="v2sparekeyr28"
ORDERS=lessons.ORDERS
METHODS=("mean","last")
ARMS=tuple(m+"_"+k for m in METHODS for k in ORDERS)
PINS=(
("4c4f9b49077dfc0e57d7ea581f5de29cdbbd19cfede3f1355857ec7d51444c19","f2d60e2ab36a24bd0011f2e22f451e097b4b1b1f042559c76ed87a746d513f09"),
("8f2665e99fe7ce1c652f6a95cb5c5e6d1f678122b710c90156e2ece0fc3625ac","ac43c2bfd6518cf9d6a51ed36615835fe8ff7699ca6c720338b786d84adeb4c8"),
("ab28740746368872e97ee8516d7eccdb6ae319b9fc922383c310ea662dde2212","e8950eff24089601a8f50499d08b396b6fbbfc00e5eca3ffd82c1d2d2f574716"))


def code():
    return dict(old=pin(previous.code()),fit=sha(Path(__file__)),cases=sha(Path(lessons.__file__)))


def place(h,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ARMS
    p=h/ROOT/str(i)/a
    assert p==p.resolve()and not any((t/".git").exists()for t in p.parents)
    return p


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


@torch.no_grad()
def collect(s,i,original):
    table={a:[]for a in ARMS}
    labels=[]
    snapshots=[]
    def capture(_,args):snapshots.append(args[0].clone())
    early=original.posts.register_forward_pre_hook(capture)
    late=original.open.register_forward_pre_hook(capture)
    try:
        for j in range(1,STEPS+1):
            paired=lessons.course(i,j)
            batch=paired["joint"]+paired["apart"]
            seen=s.lines([line for line,y in batch])
            assert len(batch)==44
            result=original(seen)
            h,mean=snapshots
            n=seen[2].sum(1)
            last=h.gather(1,(n-1)[:,None,None].expand(len(n),1,cell.H)).squeeze(1)
            final=torch.cat((last,mean[:,cell.H:]),1)
            snapshots.clear()
            packet=torch.tensor([y for line,y in batch])
            assert torch.equal(packet[:22],packet[22:])
            labels.append(packet[:22])
            for m,values in (("mean",mean),("last",final)):
                if j in (1,210,640):
                    model=Gate(m)
                    model.load_state_dict(original.state_dict(),strict=True)
                    newer=model(seen)
                    assert all(torch.equal(a,b)for a,b in zip(result[1:],newer[1:],strict=True))
                    assert torch.equal(newer[0],F.linear(values,model.open.weight,model.open.bias))
                for k,v in zip(ORDERS,values.chunk(2),strict=True):table[m+"_"+k].append(v)
    finally:early.remove();late.remove()
    y=torch.cat(labels)
    assert y.bincount().tolist()==[6400,4480,3200]
    return {k:(torch.cat(v),y)for k,v in table.items()}


def train(h,i,a,phase,pack,original,ref):
    start=time.monotonic()
    guard(h,start)
    early=phase=="pre"
    assert early or phase=="fit"
    d=place(h,i,a)
    d.mkdir(exist_ok=True,parents=True)
    file=d/(phase+".json")
    m,k=a.split("_")
    model=Gate(m)
    model.load_state_dict(original.state_dict(),strict=True)
    model.requires_grad_(False)
    model.open.requires_grad_(True)
    x,y=pack
    w=torch.tensor([1.,3200/4480,1.])
    assert abs(float(w[y].sum())-12800)<.1
    cfg=dict(i=i,arm=a,steps=STEPS,code=code(),origin=ref["mark"]["file"],start=fingerprint(model.state_dict()),
             old=untouched(model),source=ref["cfg"]["source"],features=fingerprint(pack),before=measure(model,x,y),
             engine=str(torch.__version__),rates=w.tolist(),lr=.05,adjust=195,pairs=DECK,course=PINS[i-1][ORDERS.index(k)])
    assert sum(p.numel()for p in model.parameters()if p.requires_grad)==195
    assert cfg["start"]==fingerprint(original.state_dict())
    if file.exists():
        v=read(file)
        assert v["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,v["mark"])
        return
    opt=torch.optim.Adam(model.open.parameters(),lr=cfg["lr"],foreach=False)
    w=torch.tensor(cfg["rates"])
    log=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["records"])==110
        u=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(u["net"],strict=True)
        opt.load_state_dict(u["opt"])
        log=pre["records"][:100]
        assert u["log"]==pin(log)
    for k in range(len(log)+1,111 if early else STEPS+1):
        r=optimise(model,opt,x,y,w)
        r["j"]=k
        if k==1 or 100<=k<=110 or k%80==0:
            r.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()),miss=measure(model,x,y))
            guard(h,start)
        if not early and k<=110:assert pre["records"][k-1]==r
        log.append(r)
        if k in (100,STEPS):
            mark=snapshot(d,k,dict(cfg=cfg,step=k,net=model.state_dict(),opt=opt.state_dict(),log=pin(log)))
    assert untouched(model)==cfg["old"]
    guard(h,start)
    spent=time.monotonic()-start
    save(file,dict(cfg=cfg,records=log,mark=mark,replay=0 if early else 10,seconds=spent))
    print("SPAREKEYR",i,a,phase,cfg["before"],log[-1]["miss"],round(spent,2),flush=True)


def load(h,i,a,device="cpu"):
    d=place(h,i,a)
    pre,end=(read(d/f"{p}.json")for p in ("pre","fit"))
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["i"]==i and cfg["arm"]==a and cfg["code"]==code()and cfg["pairs"]==DECK
    assert cfg["steps"]==STEPS and cfg["adjust"]==195 and end["replay"]==10
    assert pre["records"]==end["records"][:110]and len(end["records"])==STEPS
    for entry,k in ((pre,100),(end,STEPS)):
        u=checkpoint(d,k,cfg,entry["mark"])
        assert u["log"]==pin(entry["records"][:k])and fingerprint(u["net"])==entry["records"][k-1]["model"]
    model=Gate(a.split("_")[0])
    model.load_state_dict(u["net"],strict=True)
    assert untouched(model)==cfg["old"]
    return model.eval().requires_grad_(False).to(device),end


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert cases.audit()==DECK
    for tag in sys.argv[4:]:
        i=int(tag)
        guard(h,time.monotonic())
        original,ref=old.start(h,i)
        _,__,surface,meta=fit.source(h,out,i)
        assert c.course(i)==fit.PINS[i-1]and meta==ref["cfg"]["source"]
        assert lessons.verify(i)[0]==PINS[i-1]
        packets=collect(surface,i,original)
        for a in ARMS:train(h,i,a,sys.argv[3],packets[a],original,ref)
