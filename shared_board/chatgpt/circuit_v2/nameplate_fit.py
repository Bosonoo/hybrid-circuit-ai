"""NAMEPLATE. A single revision of the established command and subject fitting."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guestword_run as prior
import nameplate_cases as c
import threader2_fit as t
from nameplate_cases import ARMS,STEPS,LR
from threader2_fit import guard,make,update,checkpoint,snapshot,fingerprint,sha,save,read,pin,torch
DECK="ace69bdd6bbcb9447be6580cf9a3eb900b819047b3dfd0ae747ffd0d4ae6d3fe"
COURSE=("284554c733a81eae939ef761de295625f678e9a815f852935f3bca3713e989c5",
        "1bea7d4c44065a01c9db7f40e8e9bd0df5fbcf8d42088670fbbca88d8afc2cbc",
        "da3e7e6cbb572f65e1f06863e717037b820ae94ec05f03fc95d38411dd0f15e8")


def scripts():
    return {**prior.scripts(),**{v:sha(Path(__file__).with_name(v+".py"))for v in
                                ("nameplate_fit","nameplate_cases","threader2_fit","guestword_counts")}}


def path(home,i,a=None):
    assert i in (1,2,3)and a in (None,*ARMS)
    d=home/"v2nameplate28"/str(i)/(a or "")
    assert d==d.resolve()and not any((x/".git").exists()for x in (d,*d.parents))
    return d


def check(home,start):
    guard(home,start)
    d=home/"v2nameplate28"
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())<2**30


def parent(home,i):
    layer,gate,s,meta,_=prior.parent(home,i)
    row,=[r for r in prior.rows("runs","guestword")if r["seed"]==i]
    assert sha(prior.path(home,i)/"repeat.json")==row["replay"]
    assert all(row[k]==v for k,v in meta.items())and c.digest()==DECK
    return layer,gate,s,dict(**meta,guest=row["exam"])


def load(home,i,a,device="cpu"):
    model,source=t.load(home,i,"rc")
    if a=="frozen":return model.to(device),None
    d=path(home,i,a)
    pre,end=[read(d/f"{x}.json")for x in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==a and cfg["i"]==i
    assert cfg["code"]==scripts()and cfg["total"]==t.PARAMETERS["rc"]and end["replay"]==10
    assert cfg["first"]==fingerprint(model.state_dict())==source["rows"][-1]["model"]
    assert cfg["lesson"]==[t.LESSONS[i-1],COURSE[i-1]][ARMS.index(a)-1]
    assert cfg["deck"]==DECK and cfg["order"]==pin(t.stream(i)[:STEPS])and cfg["steps"]==STEPS
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert len(end["rows"])==STEPS and len(pre["rows"])==110 and pre["rows"]==end["rows"][:110]
    for f,j in ((pre,100),(end,STEPS)):
        r=checkpoint(d,j,cfg,f["mark"])
        assert r["log"]==pin(f["rows"][:j])and fingerprint(r["net"])==f["rows"][j-1]["model"]
    model.load_state_dict(r["net"],strict=True)
    return model.eval().requires_grad_(False).to(device),end


def train(home,i,a,phase,packet,meta,course,order):
    assert a in ARMS[1:]and phase in ("check","pre","fit")
    seed=5219567+i*97
    torch.manual_seed(seed)
    model,ref=t.load(home,i,"rc")
    model.requires_grad_(True).train()
    opt=torch.optim.Adam(model.parameters(),lr=LR,foreach=False)
    assert meta["topic"]==fingerprint(model.state_dict())==ref["rows"][-1]["model"]
    cfg=dict(i=i,arm=a,total=t.PARAMETERS["rc"],deck=DECK,first=meta["topic"],guest=meta["guest"],
             writer=meta["net"],deposit=meta["model"],lesson=course,order=pin(order),steps=STEPS,
             rates=LR,engine=str(torch.__version__),packet=fingerprint(packet),seed=seed,code=scripts(),
             view=meta["view"],batch=t.w.BATCH,clip=1)
    if phase=="check":
        record=update(model,opt,packet[order[0]])
        assert record["norm"]>0. and fingerprint(model.state_dict())!=cfg["first"]
        print("NAMEPLATE",i,a,"checked",cfg["total"],record,flush=True)
        return
    d=path(home,i,a)
    d.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    early=phase=="pre"
    dest=d/(phase+".json")
    if dest.exists():
        obj=read(dest)
        assert obj["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,obj["mark"])
        return
    trace=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["rows"])==110
        saved=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        trace.extend(pre["rows"][:100])
        assert saved["log"]==pin(trace)
    for j in range(len(trace)+1,111 if early else STEPS+1):
        record=update(model,opt,packet[order[j-1]])
        record.update(j=j,index=order[j-1])
        if j in (1,100,STEPS)or 101<=j<=110 or j%64==0:
            record.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            check(home,start)
        if not early and 101<=j<=110:assert record==pre["rows"][j-1]
        trace.append(record)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    check(home,start)
    elapsed=time.monotonic()-start
    save(dest,dict(cfg=cfg,mark=mark,rows=trace,replay=0 if early else 10,seconds=elapsed))
    print("NAMEPLATE",i,a,phase,len(trace),round(trace[-1]["loss"],5),round(elapsed,3),flush=True)


def phase(home,i,key):
    start=time.monotonic()
    check(home,start)
    _,_,s,meta=parent(home,i)
    raw=[list(a)for a in zip(*c.lessons(i),strict=True)]
    assert [pin(a)for a in raw]==[t.LESSONS[i-1],COURSE[i-1]]
    order=t.stream(i)[:STEPS]
    assert sorted(order)==list(range(STEPS))
    one,two=([make(s,batch)for batch in data]for data in raw)
    for x,y in zip(one,two,strict=True):
        assert all(torch.equal(v,u)for v,u in zip(x[1:],y[1:],strict=True))
        change=(x[0]!=y[0]).any(-1)
        assert int(change.sum())==4
        assert ((change.sum(1)>0)==((x[2]>=3)&(x[3]>0))).all()
    for a,batches,course in zip(ARMS[1:],(one,two),raw,strict=True):
        train(home,i,a,key,batches,meta,pin(course),order)
    check(home,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[2]=="check":c.check()
    for tag in sys.argv[3:]:phase(Path(sys.argv[1]),int(tag),sys.argv[2])
