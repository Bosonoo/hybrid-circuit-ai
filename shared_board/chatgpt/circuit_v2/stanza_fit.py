"""STANZA. Same fitted command path, separate controlled continuations."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotboxr_fit as base
from ballotboxr_fit import fit,torch,read,sha,pin,save,checkpoint,snapshot,fingerprint,STEPS,Vote,Receiver,NEW
import stanza_teach as lessons
from hallpassr_cases import seal
import stanza_cell as cell
from stanza_cell import ARMS,Edit,Merged

ROOT="v2stanza28"
DECK="00c6d1b6da6cb48b45a7fc00a5261f439561ef018ab6219b9394df1086fc92b8"


def code():
    return dict(parent=pin(base.code()),cross=[sha(Path(__file__).with_name("tagline_"+s+".py"))for s in ("cell","teach","fit")],
                adapter=sha(Path(cell.__file__)),cases=sha(Path(lessons.c.__file__)),teach=sha(Path(lessons.__file__)),
                phrase=sha(Path(lessons.c.question.__file__)),fit=sha(Path(__file__)))


def place(h,i,a):
    assert h.resolve()==h and h.is_dir()and i in (1,2,3)and a in ("before",*ARMS)
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and not any((q/".git").exists()for q in d.parents)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def train(h,i,a,phase,source,pack,manifest,before):
    t=time.monotonic()
    guard(h,t)
    assert phase in ("pre","fit")and a in ARMS
    early=phase=="pre"
    d=place(h,i,a)
    d.mkdir(parents=True,exist_ok=True)
    path=d/(phase+".json")
    seed=2811450+i*7121
    torch.manual_seed(seed)
    model=Edit(a).train().requires_grad_(True)
    cfg=dict(i=i,arm=a,code=code(),source=source,start=fingerprint(model.state_dict()),
         engine=str(torch.__version__),before=lessons.measure(model,pack),seed=seed,steps=STEPS,anchor=.1,extra=.25,
         practice=.5*int(a in ("practice","combined")),guided=.25,lr=.003,adjust=NEW,deck=DECK,**manifest)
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
        entry=lessons.update(model,opt,pack[index],k,a)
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
    print("STANZA",i,a,phase,cfg["before"],log[-1]["miss"],round(elapsed,2),flush=True)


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
    vote=Edit(a)
    vote.load_state_dict(v["net"],strict=True)
    assert cfg["course"]==lessons.PINS[i-1]
    return vote.eval().requires_grad_(False).to(device),end


def initial(h,i,net):
    vote,rec=base.load(h,i,"guide")
    assert rec["cfg"]["source"]["threader"]==fingerprint(net.state_dict())
    assert all(not p.requires_grad for p in vote.parameters())
    return vote,rec["mark"]["file"]


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert seal()==DECK
    for key in sys.argv[4:]:
        i=int(key)
        guard(h,time.monotonic())
        floor,net,s,source=fit.source(h,out,i)
        before,basefile=initial(h,i,net)
        digest=fingerprint(before.state_dict())
        earlier=lessons.guide.materials(i)
        t=time.monotonic()
        pack,tags=lessons.packets(s,net,before,i,"cross",earlier,lambda:guard(h,t))
        tags["basefile"]=basefile
        fixed=read(h/"v2tagline28"/str(i)/"cross"/"fit.json")
        assert all(fixed["cfg"][k]==v for k,v in tags.items())
        for a in ARMS:
            print("STANZA",i,a,"ready",round(time.monotonic()-t,2),flush=True)
            train(h,i,a,sys.argv[3],source,pack,tags,before)
            assert fingerprint(before.state_dict())==digest and source["threader"]==fingerprint(net.state_dict())
            if a=="cross":
                doc=read(place(h,i,a)/(sys.argv[3]+".json"))
                for r,base0 in zip(doc["records"],fixed["records"]):
                    assert {k:v for k,v in r.items()if k!="practice"}==base0
        del pack
