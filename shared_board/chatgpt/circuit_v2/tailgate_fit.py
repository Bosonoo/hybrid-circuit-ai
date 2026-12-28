"""TAILGATE. Compare evidence from the first, last or average site at unchanged width."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplater_fit as old
import tailgate_cases as cases
from switchplater_fit import (fit,run,c,cell,torch,read,sha,save,pin,fingerprint,snapshot,checkpoint,
                             F,STEPS,untouched,measure,optimise)

ROOT="v2tailgate28"
ARMS=("mean","first","last")
DECK="8d738dc703d30f03e2e6e69731a2b1974f7e64a20cb9548813e5106bf8d843e3"


def code():
    return dict(old=pin(old.code()),cell=sha(Path(__file__)),pairs=sha(Path(cases.__file__)))


def place(h,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ARMS
    p=h/ROOT/str(i)/a
    assert p==p.resolve()and not any((t/".git").exists()for t in p.parents)
    return p


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


class Gate(cell.Contact):
    def __init__(self,kind):
        super().__init__()
        assert kind in ARMS
        self.kind=kind

    def forward(self,seen,mode="both"):
        # Capture the same local current already used by the link scores.
        sites=[]
        valid=seen[2]
        def collect(_,args):sites.append(args[0])
        def choose(_,args):
            h=sites.pop()
            n=valid.sum(1)
            last=h.gather(1,(n-1)[:,None,None].expand(len(n),1,cell.H)).squeeze(1)
            if self.kind=="mean":return args
            return (torch.cat((last if self.kind=="last"else h[:,0],args[0][:,cell.H:]),1),)
        start=self.posts.register_forward_pre_hook(collect)
        route=self.open.register_forward_pre_hook(choose,prepend=True)
        try:
            answer=super().forward(seen,mode)
            assert not sites
            return answer
        finally:
            start.remove()
            route.remove()


@torch.no_grad()
def collect(s,i,original):
    features={k:[]for k in ARMS}
    labels=[]
    def capture(_,args):features["mean"].append(args[0])
    def hidden(_,args):records.append(args[0])
    def note(n):
        h=records.pop()
        features["first"].append(torch.cat((h[:,0],features["mean"][-1][:,cell.H:]),1))
        last=h.gather(1,(n-1)[:,None,None].expand(len(n),1,cell.H)).squeeze(1)
        features["last"].append(torch.cat((last,features["mean"][-1][:,cell.H:]),1))
    records=[]
    a=original.open.register_forward_pre_hook(capture)
    b=original.posts.register_forward_pre_hook(hidden)
    try:
        for j in range(1,STEPS+1):
            seen,tag,*_=fit.make(s,c.sample(i,j,"guide"))
            results=original(seen)
            note(seen[2].sum(1))
            labels.append(tag)
            if j in (1,16,259,640):
                for key in ARMS:
                    other=Gate(key)
                    other.load_state_dict(original.state_dict(),strict=True)
                    new=other(seen)
                    assert all(torch.equal(x,y)for x,y in zip(results[1:],new[1:],strict=True))
                    expected=F.linear(features[key][-1],original.open.weight,original.open.bias)
                    assert torch.equal(new[0],expected)
    finally:
        a.remove()
        b.remove()
    assert not records and all(len(t)==STEPS for t in features.values())
    y=torch.cat(labels)
    assert y.bincount().tolist()==[6400,2240,320]
    return {arm:(torch.cat(batch),y)for arm,batch in features.items()}


def reference(h,i,phase):
    path=old.place(h,i,"balance")
    doc=read(path/(phase+".json"))
    assert doc["cfg"]["code"]==old.code()
    return doc


def train(h,i,a,phase,pack,original,ref):
    start=time.monotonic()
    guard(h,start)
    early=phase=="pre"
    assert early or phase=="fit"
    d=place(h,i,a)
    d.mkdir(exist_ok=True,parents=True)
    file=d/(phase+".json")
    model=Gate(a)
    model.load_state_dict(original.state_dict(),strict=True)
    model.requires_grad_(False)
    model.open.requires_grad_(True)
    parent=reference(h,i,phase)
    cfg=dict(parent["cfg"],arm=a,code=code(),pairs=DECK,features=fingerprint(pack))
    assert cfg["source"]==ref["cfg"]["source"]and cfg["start"]==fingerprint(model.state_dict())
    assert cfg["adjust"]==sum(p.numel()for p in model.parameters()if p.requires_grad)==195
    if a=="mean":assert cfg["features"]==parent["cfg"]["features"]
    x,y=pack
    cfg["before"]=measure(model,x,y)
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
        if a=="mean":assert parent["records"][k-1]==r
        log.append(r)
        if k in (100,STEPS):
            mark=snapshot(d,k,dict(cfg=cfg,step=k,net=model.state_dict(),opt=opt.state_dict(),log=pin(log)))
    assert untouched(model)==cfg["old"]
    guard(h,start)
    spent=time.monotonic()-start
    save(file,dict(cfg=cfg,records=log,mark=mark,replay=0 if early else 10,seconds=spent))
    print("TAILGATE",i,a,phase,cfg["before"],log[-1]["miss"],round(spent,2),flush=True)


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
    model=Gate(a)
    model.load_state_dict(u["net"],strict=True)
    assert untouched(model)==cfg["old"]
    if a=="mean":assert end["records"]==reference(h,i,"fit")["records"]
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
        packets=collect(surface,i,original)
        for a in ARMS:train(h,i,a,sys.argv[3],packets[a],original,ref)
