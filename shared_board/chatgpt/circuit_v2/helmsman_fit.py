"""Calibrate new acknowledgements and matched opposite orders with the earlier lessons intact."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import helmsman_cases as case
import helmsman_cell as signals
import coxswain_fit as base
from coxswain_fit import Floor,torch,sha,fingerprint,read,save,STEPS,DECK,checkpoint,snapshot,stream
from helmsman_cell import Helm,PARAMS,F
from helmsman_cases import ARMS,MODES,pin
ROOT="v2helmsman29"
EXTRA="7074c3c0f42dee6fe8c3ee75317487c9eef816a88b29c32a95343119f907b8e0"
PRAC=("a8f3f631be5d82b2e1bf9f337e62c290102269aad9c02935d237c0145330ed35",
      "858b033a82810108bb6bff1bdfa45bcf01432658d216ebabaa1292981d71b8bb",
      "0db40ae445a113ad2c6ab0771914831490cbeef6b040a3fd11a024c7c1e7729e")


def code():
    return dict(base=pin(base.code()),study=sha(Path(__file__)),task=sha(Path(case.__file__)),
                net=sha(Path(signals.__file__)))


def setup():
    base.setup()
    assert pin(case.trials())==EXTRA and PARAMS==7047


def place(h,i,arm=""):
    assert i in (1,2,3)and arm in ("",*ARMS)and h.is_dir()and h.resolve()==h
    d=h/ROOT/str(i)/arm
    assert d==d.resolve()and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**31


@torch.no_grad()
def packets(h,i,floor,t):
    _,proof=base.load(h,i,"direct")
    mat,info=base.packets(h,i,floor,t)
    assert all(proof["cfg"][k]==v for k,v in info.items())
    orig,_,_=case.learning(i)
    more=[case.extra(i,z)for z in range(len(orig))]
    assert pin(more)==PRAC[i-1]
    material=[];pieces=0
    for idx,(batch,extra)in enumerate(zip(orig,more,strict=True)):
        memory=floor.deposit([x[0]for x in batch])[-1].repeat_interleave(4,0)
        def detail(variation,epoch):
            words,y=zip(*case.messages(extra,idx,variation,epoch),strict=True)
            obs,goal,_,_=base.old.pack(floor,words,y,[-1]*len(words),memory)
            return obs,goal
        views=[detail(False,0),detail(True,0),detail(True,1)]
        assert all(torch.equal(v[1],views[0][1])and torch.equal(v[0][2],views[0][0][2])for v in views)
        pieces+=int(views[0][0][2].sum())
        material.append((mat[idx][:3],views))
        if idx%20==0:guard(h,t)
    assert floor.digest()==floor.mark["weights"]
    return material,dict(initial=info["initial"],practice=PRAC[i-1],author=info["author"],
             old=pin(proof["cfg"]),base=info["material"],order=info["order"],
             material=fingerprint(material),pieces=info["pieces"]+8*pieces)


def combined(model,arm,v,flip):
    old,views=v
    earlier,row=base.cell.lesson(model,old[flip])
    second,added=base.cell.lesson(model,old[2])
    obs,y=views[1+flip if arm.startswith("balanced")else 0]
    action=model(obs)[0]
    new=F.nll_loss(action,y)
    score=action.argmax(1).eq(y)
    loss=(earlier+second+new)/3
    row.update(new_yes=added["yes"],more=added["n"],terms=int(obs[2].sum())+added["pieces"],
       recent=int(score.sum()),twins=int(score.view(8,4)[:,2:].all(1).sum()),
       active=int(y.numel()),sweep=round(float(second.detach())*1.e6),
       command2=round(float(new.detach())*1.e6),total=round(float(loss.detach())*1.e6))
    return loss,row


def fit(h,i,mode,a,material,info,t):
    assert mode in ("pre","fit")and a in ARMS
    d=place(h,i,a)
    dest=d/(mode+".json")
    pre=mode=="pre"
    seed=194983+i*557
    torch.manual_seed(seed)
    model=Helm(a.endswith('mix')).train()
    assert fingerprint(model.state_dict())==info["initial"]
    cfg=dict(seed=i,arm=a,init=seed,steps=STEPS,lr=.004,n=PARAMS,added=0,deck=DECK,exam=EXTRA,
             engine=str(torch.__version__),code=code(),start=fingerprint(model.state_dict()),**info)
    if dest.exists():
        record=read(dest)
        assert record["cfg"]==cfg
        checkpoint(d,100 if pre else STEPS,cfg,record["mark"])
        return
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],foreach=False)
    trace=[]
    if not pre:
        early=read(d/"pre.json")
        assert early["cfg"]==cfg and len(early["rows"])==110
        q=checkpoint(d,100,cfg,early["mark"])
        model.load_state_dict(q["net"],strict=True)
        opt.load_state_dict(q["opt"])
        trace=early["rows"][:100]
        assert q["log"]==pin(trace)
    order=stream(i)
    assert pin(order)==info["order"]
    t0=time.monotonic()
    for j in range(1+len(trace),111 if pre else STEPS+1):
        k=order[j-1]
        flip=((j-1)//128)%2
        opt.zero_grad(set_to_none=True)
        loss,row=combined(model,a,material[k],flip)
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        row.update(step=j,batch=k,mirror=flip,norm=round(float(norm)*1.e6))
        if j==1 or 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()),
                       writer=fingerprint(model.state_dict()))
            guard(h,t)
        if not pre and j<=110:assert row==early["rows"][j-1]
        trace.append(row)
        if j in (100,STEPS):mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    elapsed=time.monotonic()-t0
    if not pre:assert sum(v["pieces"]+v["terms"]for v in trace)==cfg["pieces"]
    assert fingerprint(material)==cfg["material"]
    save(dest,dict(cfg=cfg,rows=trace,mark=mark,seconds=elapsed,replay=0 if pre else 10))
    print("HELMSMAN",i,a,j,trace[-1]["writer"][:12],trace[-1]["new_yes"],round(elapsed,1),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    x,y=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert cfg["deck"]==DECK and cfg["exam"]==EXTRA and cfg["practice"]==PRAC[i-1]
    assert cfg["engine"]==str(torch.__version__)and cfg["n"]==PARAMS and cfg["added"]==0
    assert cfg["order"]==pin(stream(i))and cfg["steps"]==STEPS and cfg["lr"]==.004
    assert len(x["rows"])==110 and len(y["rows"])==STEPS and x["rows"]==y["rows"][:110]and y["replay"]==10
    for r,j in ((x,100),(y,STEPS)):
        q=checkpoint(d,j,cfg,r["mark"])
        assert q["log"]==pin(r["rows"][:j])and fingerprint(q["net"])==r["rows"][j-1]["model"]
    dst=Helm(a.endswith("mix")).eval().requires_grad_(False)
    dst.load_state_dict(q["net"],strict=True)
    assert fingerprint(dst.state_dict())==y["rows"][-1]["writer"]
    return dst,y


def phase(h,out,i,mode):
    t=time.monotonic()
    place(h,i)
    guard(h,t)
    floor=Floor(h,out,i)
    mat,info=packets(h,i,floor,t)
    for a in ARMS:fit(h,i,mode,a,mat,info,t)
    if mode=="fit":
        proofs=[load(h,i,a)[1]["rows"]for a in ARMS]
        for name in ("batch","pieces","terms","mirror","more","active"):
            assert len({pin([r[name]for r in trace])for trace in proofs})==1
        print("HELMSMAN matched starts and restarts",info["pieces"],flush=True)
    guard(h,t)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:phase(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
