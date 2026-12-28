"""COXSWAIN. Train task selection with and without clause supervision, then discard the observer."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fairlead_fit as old
import coxswain_cases as task
from coxswain_cases import ARMS,MODES
from fairlead_fit import (Floor,cell,Decide,torch,read,save,sha,pin,fingerprint,snapshot,
                           checkpoint,STEPS,DECK,stream,PARAMS)
from fairlead_cell import nn,F

ROOT="v2coxswain28"
ADDED=147
PRAC=("d39a8ef99be80b38753bbd1ce48c5edb41c499bf511e824809d8f4584470161d",
      "2884825c4c07034079e90685d844b62f760c20439aeba1b4775a45cbbf8ffaa9",
      "8a9186d8c759147822ac45a6b4de56fbda2866900994941d93482fe0b83e2858")
EXTRA="2b6c891590826fd9130dd0e9e41d36e523b125f1b9a8ae886106536d07c11a22"


def code():
    return dict(base=pin(old.code()),study=sha(Path(__file__)),task=sha(Path(task.__file__)))


def setup():
    old.setup()
    assert task.shield()==EXTRA and PARAMS==7047


def place(h,i,arm=""):
    assert i in (1,2,3)and arm in ("",*ARMS)and h.is_dir()and h.resolve()==h
    d=h/ROOT/str(i)/arm
    assert d==d.resolve()and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**31


def targets(extra,valid):
    roles=[]
    for k in (3,4):
        y=torch.full(valid.shape,-100,dtype=torch.long)
        for j,r in enumerate(extra):
            if r[1]>=2:
                assert len(r[k])==int(valid[j].sum())
                y[j,:len(r[k])]=torch.tensor(r[k])
        roles.append(y)
    a,b=roles
    assert torch.equal(a>=0,b>=0)and not torch.equal(a,b)
    assert all(torch.equal((a==n).sum(1),(b==n).sum(1))for n in range(3))
    return a,b


@torch.no_grad()
def packets(h,i,floor,t):
    registered=old.load(h,i,"across")[1]["cfg"]
    assert registered["source"]==floor.mark
    orig,aux,alternate=old.learning(i)
    assert old.source.COURSE[i-1]==pin(orig) and old.ALT[i-1]==pin(alternate)and old.source.KEYS[i-1]==pin(aux)
    more=[task.extra(i,k,r)for k,r in enumerate(orig)]
    assert pin(more)==PRAC[i-1]
    material=[];plain=[]
    for idx,(base,alter,x)in enumerate(zip(orig,alternate,more,strict=True)):
        history=floor.deposit([r[0]for r in base])
        after=history[-1].repeat_interleave(4,0)
        before=after.clone()
        for k,(lines,_,_,r) in enumerate(base):
            if r[2][0]in lines:before[k*4+2]=history[lines.index(r[2][0])][k]
        def batch(ex):return old.pack(floor,*zip(*(v for r in ex for v in r[-1]),strict=True),before)
        a,b=batch(base),batch(alter)
        plain.append((a,b))
        added=old.pack(floor,*zip(*(z[:3]for z in x),strict=True),after)
        roles=targets(x,added[0][2])
        material.append((a,b,added,*roles))
        if idx%20==0:guard(h,t)
    assert floor.mark["weights"]==floor.digest()
    assert registered["data"]==fingerprint(plain)
    return material,dict(practice=PRAC[i-1],author=floor.mark,old=pin(registered),base=registered["data"],
        order=registered["order"],material=fingerprint(material),initial=registered["start"],
        pieces=registered["pieces"]+8*sum(int(m[2][0][2].sum())for m in material))


def fresh():
    net=Decide()
    read=nn.Linear(48,3)
    nn.init.zeros_(read.weight)
    nn.init.zeros_(read.bias)
    assert sum(u.numel()for u in read.parameters())==ADDED
    return nn.ModuleDict(dict(main=net,read=read))


def combined(model,arm,v,flip):
    base,row=cell.lesson(model.main,v[flip])
    layers=[]
    handle=model.main.select.register_forward_pre_hook(lambda _,args:layers.append(args[0]))
    try:added,new=cell.lesson(model.main,v[2])
    finally:handle.remove()
    features,=layers
    answer=model.read(features)
    label=v[4 if arm=="shuffle"else 3]
    assert label.shape==answer.shape[:2]
    aux=F.cross_entropy(answer.flatten(0,1),label.flatten())
    cost=.5*(base+added)+(.0 if arm=="direct"else .5)*aux
    row.update(extra=new["objective"],new_yes=new["yes"],more=new["n"],terms=new["pieces"],
          clauses=int((label>=0).sum()),matches=int((answer.argmax(2)==label).sum()),
          aux=round(float(aux.detach())*1.e6),total=round(float(cost.detach())*1.e6))
    return cost,row


def fit(h,i,mode,a,material,info,t):
    assert mode in ("pre","fit")and a in ARMS
    d=place(h,i,a)
    dest=d/(mode+".json")
    pre=mode=="pre"
    seed=194983+i*557
    torch.manual_seed(seed)
    model=fresh().train()
    assert fingerprint(model.main.state_dict())==info["initial"]
    cfg=dict(seed=i,arm=a,init=seed,steps=STEPS,lr=.004,n=PARAMS,added=ADDED,deck=DECK,exam=EXTRA,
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
                       writer=fingerprint(model.main.state_dict()))
            guard(h,t)
        if not pre and j<=110:assert row==early["rows"][j-1]
        trace.append(row)
        if j in (100,STEPS):mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    elapsed=time.monotonic()-t0
    if not pre:assert sum(v["pieces"]+v["terms"]for v in trace)==cfg["pieces"]
    assert fingerprint(material)==cfg["material"]
    assert (model.read.weight.count_nonzero()==0)==(a=="direct")
    save(dest,dict(cfg=cfg,rows=trace,mark=mark,seconds=elapsed,replay=0 if pre else 10))
    print("COXSWAIN",i,a,j,trace[-1]["writer"][:12],trace[-1]["new_yes"],round(elapsed,1),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    x,y=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert cfg["deck"]==DECK and cfg["exam"]==EXTRA and cfg["practice"]==PRAC[i-1]
    assert cfg["engine"]==str(torch.__version__)and cfg["n"]==PARAMS and cfg["added"]==ADDED
    assert cfg["order"]==pin(stream(i))and cfg["steps"]==STEPS and cfg["lr"]==.004
    assert len(x["rows"])==110 and len(y["rows"])==STEPS and x["rows"]==y["rows"][:110]and y["replay"]==10
    for r,j in ((x,100),(y,STEPS)):
        q=checkpoint(d,j,cfg,r["mark"])
        assert q["log"]==pin(r["rows"][:j])and fingerprint(q["net"])==r["rows"][j-1]["model"]
    full=fresh().eval().requires_grad_(False)
    full.load_state_dict(q["net"],strict=True)
    dst=Decide().eval().requires_grad_(False)
    dst.load_state_dict(full.main.state_dict(),strict=True)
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
        proofs=[]
        for a in ARMS:
            net,y=load(h,i,a)
            proofs.append(y["rows"])
            x=mat[0][2][0]
            q=checkpoint(place(h,i,a),STEPS,y["cfg"],y["mark"])
            full=fresh()
            full.load_state_dict(q["net"],strict=True)
            assert all(torch.equal(v,u)for v,u in zip(net(x),full.main(x),strict=True))
        for names in ("batch","pieces","terms","mirror","clauses"):
            assert len({pin([r[names]for r in arm])for arm in proofs})==1
        print("COXSWAIN matched restart and projection removal",info["pieces"],flush=True)
    guard(h,t)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:phase(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
