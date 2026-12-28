"""BALLOTBOXR. Equal exposure and dimension for competing command reads."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuepostr_fit as old
from cuepostr_fit import fit,torch,read,sha,pin,save,checkpoint,snapshot,fingerprint,c,STEPS,DECK
import ballotboxr_teach as lessons
import ballotbox_fit as original
import ballotbox_cell as cell
from ballotbox_cell import Vote,Receiver,ARMS,NEW

ROOT="v2ballotboxr28"


def code():
    return dict(parent=pin(original.code()),cases=sha(Path(lessons.change.__file__)),teach=sha(Path(lessons.__file__)),cell=sha(Path(cell.__file__)),
                fit=sha(Path(__file__)))


def place(h,i,a):
    assert h.resolve()==h and h.is_dir()and i in (1,2,3)and a in ("before",*ARMS)
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and not any((q/".git").exists()for q in d.parents)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def train(h,i,a,phase,source,pack,manifest):
    t=time.monotonic()
    guard(h,t)
    assert phase in ("pre","fit")and a in ARMS
    early=phase=="pre"
    d=place(h,i,a)
    d.mkdir(parents=True,exist_ok=True)
    path=d/(phase+".json")
    seed=2811450+i*7121
    torch.manual_seed(seed)
    model=Vote(a)
    cfg=dict(i=i,arm=a,code=code(),source=source,start=fingerprint(model.state_dict()),
         engine=str(torch.__version__),before=lessons.measure(model,pack),seed=seed,steps=STEPS,anchor=.1,
         guided=.25 if a=="guide"else 0.,lr=.02,adjust=NEW,deck=DECK,**manifest)
    if path.exists():
        doc=read(path)
        assert doc["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,doc["mark"])
        return
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],foreach=False)
    log=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["records"])==110
        v=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(v["net"],strict=True)
        opt.load_state_dict(v["opt"])
        log=pre["records"][:100]
        assert v["log"]==pin(log)
    order=lessons.schedule(i)
    assert pin(order)==cfg["order"] and len(order)==STEPS
    for k in range(len(log)+1,111 if early else STEPS+1):
        index=order[k-1]
        entry=lessons.update(model,opt,pack[index],k)
        entry["block"]=index
        if k in (1,100,110,320,STEPS):
            entry["miss"]=lessons.measure(model,pack)
        if k==1 or 100<=k<=110 or k%80==0:
            entry.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            guard(h,t)
        if not early and k<=110:assert entry==pre["records"][k-1]
        log.append(entry)
        if k in (100,STEPS):
            saved=snapshot(d,k,dict(cfg=cfg,step=k,net=model.state_dict(),opt=opt.state_dict(),log=pin(log)))
    elapsed=time.monotonic()-t
    guard(h,t)
    assert pin([fingerprint(v)for v in pack])==cfg["features"]
    save(path,dict(cfg=cfg,records=log,replay=0 if early else 10,seconds=elapsed,mark=saved))
    print("BALLOTBOXR",i,a,phase,cfg["before"],log[-1]["miss"],round(elapsed,2),flush=True)


def load(h,i,a,device="cpu"):
    d=place(h,i,a)
    pre,end=(read(d/f"{p}.json")for p in ("pre","fit"))
    cfg=end["cfg"]
    assert cfg==pre["cfg"] and cfg["deck"]==DECK and cfg["i"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert end["replay"]==10 and cfg["steps"]==STEPS and cfg["adjust"]==NEW
    assert pre["records"]==end["records"][:110] and len(end["records"])==STEPS
    assert [r["block"]for r in end["records"]]==lessons.schedule(i)
    for entry,k in ((pre,100),(end,STEPS)):
        v=checkpoint(d,k,cfg,entry["mark"])
        assert v["log"]==pin(entry["records"][:k])and fingerprint(v["net"])==entry["records"][k-1]["model"]
    vote=Vote(a)
    vote.load_state_dict(v["net"],strict=True)
    return vote.eval().requires_grad_(False).to(device),end


def same(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    return all(same(x,y)for x,y in zip(a,b,strict=True))


@torch.no_grad()
def initial(floor,net,s,i):
    import bookcloth_cell as subject
    examples=lessons.materials(i)[0][:22]
    view=s.lines([line for line,y in examples])
    n=len(examples)
    bank=floor.initial(n)
    context=subject.empty(bank)
    ref=subject.contact(floor,net,bank,view,context,"both")
    more=subject.contact(floor,net,ref[0],view,ref[3],"both")
    for a in ARMS:
        before=Receiver(net,Vote(a))
        top=subject.contact(floor,before,bank,view,context,"both")
        assert same(top,ref)
        assert same(more,subject.contact(floor,before,top[0],view,top[3],"both"))
    return fingerprint((ref,more))


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert c.audit()==DECK
    for key in sys.argv[4:]:
        i=int(key)
        t=time.monotonic()
        guard(h,t)
        floor,net,s,source=fit.source(h,out,i)
        parity=initial(floor,net,s,i)
        pack,meta=lessons.packets(s,net,i,lambda:guard(h,t))
        meta["parity"]=parity
        print("BALLOTBOXR",i,"ready",round(time.monotonic()-t,2),flush=True)
        for a in ARMS:train(h,i,a,sys.argv[3],source,pack,meta)
        assert source["threader"]==fingerprint(net.state_dict())
        del pack
