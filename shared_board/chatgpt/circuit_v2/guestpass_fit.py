"""GUESTPASS. Frozen feature generation, pooled inhibition and restart."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guestpass_cases as c
import guestpass_cell as cell
import vouch_run as old
from guestpass_cases import ARMS,STEPS,RATE,BATCH,pin
from guestpass_cell import torch,F,UNITS,SIZE
from byname_fit import sha,save,read,snapshot,checkpoint,fingerprint
DECK="5f305a81374d8097938b1f5520aa10cef7e3092cf812ad630228df42ece81ca5"
COURSE=("5d9cde71815d66e6f9a2b1912456dea0a053ee80838e3d8ce228dbe50ad0c983",
        "25cad3ecc8d81e7e5c6c8c4c7faea06c211baeb7e76803f1361a133780b8cc3c",
        "dbb010914d9fb3585796d4dcda13189b1a9e48c58f0e37d181544e7be7549681")


def scripts():
    return dict(old.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                    ("guestpass_cases","guestpass_cell","guestpass_fit")})


def dest(home,i,arm=None):
    assert arm in (None,*ARMS)and i in (1,2,3)
    d=home/"v2guestpass28"/str(i)/(arm or "")
    assert d.resolve()==d and not any((x/".git").exists()for x in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(home,t):
    import shutil
    assert shutil.disk_usage(home).free>=17*2**30 and time.monotonic()-t<3600
    assert sum(z.stat().st_size for z in (home/"v2guestpass28").rglob("*")if z.is_file())<2**30


def parent(home,i):
    floor,gate,s,r,_,_=old.restore(home,i)
    assert pin(c.deck())==DECK
    assert not any(p.requires_grad for p in gate.parameters())
    return (floor,gate,s),dict(floor=r["model"],gate=r["controller"],exam=r["exam"],replay=r["replay"])


@torch.no_grad()
def prepare(net,lines,check=False):
    floor,gate,s=net
    memory=floor.initial(len(lines))
    subject=cell.floor.empty(memory)
    powers=[]
    for words in zip(*lines,strict=True):
        obs=s.lines(list(words))
        result,detail=cell.floor.contact(floor,gate,memory,obs,subject,way="settle",method="invite",check=check)
        after,_,_,kept,_,marks,_=result
        addr=floor.activity(obs)[0]
        powers.append(cell.features(addr,obs[2],memory,subject,marks,detail))
        memory,subject=after,kept
    x=torch.stack(powers)
    assert torch.isfinite(x).all()and x.shape==(len(lines[0]),len(lines),cell.CHANNELS)
    return x


def make(i):
    torch.manual_seed(5193307+i*101)
    return cell.GuardCurrent()


def learn(model,arm,x,t,opt):
    signal,state,logits=cell.scan(model,x,arm)
    assert state.abs().max()<=1.00001 and 0.<=signal.min()and signal.max()<=1.
    out=logits.squeeze(2)
    loss=F.binary_cross_entropy_with_logits(out,t,pos_weight=t.new_tensor(3.))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    norm=model.returned.weight.grad.norm().item()
    opt.step()
    mark=signal.detach().squeeze(2)>=.5
    failure=(mark&~t.bool()).sum().item()
    found=(mark&t.bool()).sum().item()
    return dict(batch=fingerprint([x,t]),found=found,extra=failure,grad=float(g),feedback=norm,loss=loss.item())


def train(home,i,arm,phase,cfg,evidence,watch):
    d=dest(home,i,arm)
    model=make(i)
    opt=torch.optim.Adam(model.parameters(),lr=RATE,foreach=False)
    first=fingerprint(model.state_dict())
    cfg=dict(**cfg,arm=arm,initial=first)
    pre=phase=="pre"
    f=d/(phase+".json")
    if f.exists():
        r=read(f)
        assert r["cfg"]==cfg
        checkpoint(d,100 if pre else STEPS,cfg,r["mark"])
        return
    series=[]
    if not pre:
        previous=read(d/"pre.json")
        assert previous["cfg"]==cfg
        p=checkpoint(d,100,cfg,previous["mark"])
        model.load_state_dict(p["net"],strict=True)
        opt.load_state_dict(p["opt"])
        series=previous["log"][:100]
        assert p["log"]==pin(series)
    start=time.monotonic()
    for j in range(len(series)+1,111 if pre else STEPS+1):
        record=learn(model,arm,*evidence[j-1],opt)
        record["step"]=j
        if j in (1,100,STEPS)or 101<=j<=110 or not j%32:
            watch()
            record.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
        if j==1:assert not record["feedback"]and record["grad"]>0
        if j==2:assert (record["feedback"]>0)==(arm=="carry")
        if not pre and j<=110:assert record==previous["log"][j-1]
        series.append(record)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(cfg=cfg,step=j,net=model.state_dict(),opt=opt.state_dict(),log=pin(series)))
    save(f,dict(cfg=cfg,log=series,mark=mark,replay=0 if pre else 10,seconds=time.monotonic()-start))
    print("GUESTPASS",i,arm,len(series),round(record["loss"],4),record["found"],record["extra"],flush=True)


def load(home,i,arm,stamp):
    d=dest(home,i,arm)
    a,b=[read(d/(v+".json"))for v in ("pre","fit")]
    cfg=b["cfg"]
    assert cfg==a["cfg"]and cfg["arm"]==arm and cfg["seed"]==i and cfg["scripts"]==scripts()
    assert cfg["source"]==stamp and cfg["lesson"]==COURSE[i-1]and cfg["deck"]==DECK
    assert len(a["log"])==110 and len(b["log"])==STEPS and b["log"][:110]==a["log"]and b["replay"]==10
    assert cfg["rate"]==RATE and cfg["steps"]==STEPS and cfg["size"]==SIZE
    model=make(i)
    assert fingerprint(model.state_dict())==cfg["initial"]
    for v,j in ((a,100),(b,STEPS)):
        p=checkpoint(d,j,cfg,v["mark"])
        assert p["log"]==pin(v["log"][:j])and fingerprint(p["net"])==v["log"][j-1]["model"]
    model.load_state_dict(p["net"],strict=True)
    return model.eval().requires_grad_(False),b


def phase(home,i,mode):
    t=time.monotonic()
    watch=lambda:guard(home,t)
    watch()
    net,stamp=parent(home,i)
    lessons=[c.practice(i,j)for j in range(1,1+STEPS)]
    assert pin(lessons)==COURSE[i-1]
    limit={"check":3,"pre":110,"fit":STEPS}[mode]
    evidence=[]
    for j in range(limit):
        words,target=zip(*lessons[j],strict=True)
        x=prepare(net,words,check=mode=="check")
        y=x.new_tensor(target).t().contiguous()
        assert y.sum()==48
        if mode=="check":
            assert torch.equal(x,prepare(net,words))
            assert torch.equal(x[:,0:1],prepare(net,words)[:,0:1])
            assert torch.equal(x[0,::2],x[0,1::2])
            model=make(i)
            z,state,_=cell.scan(model,x,"carry")
            assert not z.any()
            choices=torch.randn(BATCH,17)
            assert torch.equal(cell.inject(choices,z[-1]),choices)
            for key in ARMS:
                trial=make(i)
                opt=torch.optim.Adam(trial.parameters(),lr=RATE,foreach=False)
                for step in range(2):
                    r=learn(trial,key,x,y,opt)
                    assert r["grad"]>0 and (r["feedback"]>0)==(key=="carry"and step==1)
            # Only the stop proposal can be changed. Remove the direct effect at zero.
            forced=cell.inject(choices,z[-1]+1.)
            assert torch.equal(choices[:,2:],forced[:,2:])and torch.equal(choices[:,0],forced[:,0])
            assert (forced[:,1]>choices[:,1]).all()
        evidence.append((x,y))
        if not (j+1)%32:watch()
    assert fingerprint(net[0].state_dict())==stamp["floor"]and fingerprint(net[1].state_dict())==stamp["gate"]
    watch()
    print("GUESTPASS",i,mode,SIZE,"signals",round(time.monotonic()-t,2),flush=True)
    if mode=="check":return
    cfg=dict(seed=i,source=stamp,engine=str(torch.__version__),rate=RATE,steps=STEPS,clip=1,positive=3,
             gain=cell.GAIN,deck=DECK,lesson=COURSE[i-1],batch=BATCH,size=SIZE,scripts=scripts())
    for arm in ARMS:train(home,i,arm,mode,cfg,evidence,watch)
    watch()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for lab in sys.argv[3:]:phase(Path(sys.argv[1]),int(lab),sys.argv[2])
