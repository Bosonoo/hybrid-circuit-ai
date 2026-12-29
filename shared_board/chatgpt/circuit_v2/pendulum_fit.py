"""PENDULUM. One decision fit, matched examples, clock and message controls."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import coxswain_fit as parent
import pendulum_cases as cases
import pendulum_cell as pulse
import handover_fit as prior_fit
import tack_fit as prior
from tack_fit import base,restore
from coxswain_fit import (old,cell,Floor,PARAMS,stream,torch,STEPS,snapshot,checkpoint,
                           fingerprint,pin,sha,read,save,setup)
from pendulum_cell import TRAIN,SIZES,extend
from loom_counts import rows

STAMP=["c390e070abe86795be1ab8e11a8b6e03a2c72b95650777ce0f85aeb3c9bd2436",
       "95da420b17ab46a65d44d7af50b9662c1354491f51d6308bfd2f4e04e3f24dde",
       "a4c3fe71c1bb09d448a5b9d992ab28339300c8d1a2c2549615b764cc32809f41"]
ROOT="v2pendulum29"
LR=prior.LR
ARMS=("direct",*TRAIN)


def guard(d,t,extra=0,limit=3600):
    assert time.monotonic()-t<limit and shutil.disk_usage(d).free>17*2**30+extra
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())+extra<384*2**20


def code():
    return dict(pretrain=pin(prior_fit.code()),fit=sha(Path(__file__)),cases=sha(Path(cases.__file__)),
        history=sha(Path(cases.old.__file__)),transfer=sha(Path(prior.__file__)),pulse=sha(Path(pulse.__file__)))


def objective(model,first,second,last):
    one,x=cell.lesson(model,first)
    two,y=cell.lesson(model,second)
    three,z=cell.lesson(model,last)
    loss=(one+two+three)/3
    result=dict(x)
    for part,name in ((y,"known_"),(z,"new_")):
        for k,v in part.items():result[name+k]=v
    result["total"]=round(1.e6*float(loss.detach()))
    return loss,result


@torch.no_grad()
def parity(h,i,sets):
    body,_=base(h,i)
    out=[]
    for a in TRAIN:
        net=extend(body,a).eval()
        count,error=0,0.
        for obs,_,_,_ in sets:
            for old_,new in zip(body(obs),net(obs),strict=True):
                assert torch.equal(old_.argmax(1),new.argmax(1))
                error=max(error,float((old_-new).abs().max()))
            count+=len(obs[0])
        assert error<3.e-5 and count==128
        out.append(dict(arm=a,n=count,scaled=round(error*1.e9),start=fingerprint(net.state_dict())))
    return out


def place(h,i,a=""):
    assert i in (1,2,3)and a in ("",*TRAIN) and h.is_dir() and h.resolve()==h
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and all(not(p/".git").exists() for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


@torch.no_grad()
def materials(h,i,d,t,record):
    floor=Floor(h,h/"v2inlet27",i)
    assert pin(cases.audit(i))==STAMP[i-1]
    reference,header=parent.packets(h,i,floor,t)
    assert all(record["cfg"][k]==v for k,v in header.items())
    earlier=cases.old.learning(i)[0]
    result=[]
    for k,(inputs,ex)in enumerate(zip(reference,earlier,strict=True)):
        after=floor.deposit([r[0]for r in ex])[-1].repeat_interleave(4,0)
        def give(lines):
            return old.pack(floor,*zip(*lines,strict=True),after)
        known=give(cases.old.practice(i)[k])
        extra=give(cases.training(i)[k])
        assert torch.equal(inputs[2][1],known[1])
        result.append((inputs[:2],known,extra))
        if k%32==0:
            guard(d,t)
            print("PENDULUM contacts",i,k,round(time.monotonic()-t,1),flush=True)
    assert floor.digest()==header["author"]["weights"]
    guard(d,t)
    return result


def cfg(i,a,record,source):
    return dict(seed=i,arm=a,n=SIZES[a],design=STAMP[i-1],prior=pin(record),parent=record["mark"]["file"],
                init=record["rows"][-1]["writer"],data=source,steps=STEPS,rate=LR,clip=1,
                order=pin(stream(i)),code=code(),engine=str(torch.__version__))


def load(h,i,a):
    assert a in ARMS
    model,parent_record=base(h,i)
    if a=="direct":return model,parent_record
    model=extend(model,a).eval().requires_grad_(False)
    d=place(h,i,a)
    p,r=[read(d/(k+".json"))for k in ("pre","fit")]
    assert p["cfg"]==r["cfg"]==cfg(i,a,parent_record,read(d.parent/"prepare.json")["features"])
    assert len(p["rows"])==110 and len(r["rows"])==STEPS and p["rows"]==r["rows"][:110]
    assert p["marks"]["100"]==r["marks"]["100"] and r["replay"]==10
    restore(d,100,p)
    restore(d,512,r)
    model.load_state_dict(restore(d,STEPS,r)["net"],strict=True)
    assert fingerprint(model.state_dict())!=r["cfg"]["init"]
    return model,r


def fit(h,i,a,mode,data,source):
    assert a in TRAIN and mode in ("pre","fit")
    d=place(h,i,a)
    t=time.monotonic()
    watch=lambda:guard(d.parent,t,4*2**20)
    watch()
    model,study=base(h,i)
    model=extend(model,a)
    assert fingerprint(model.state_dict())==next(q["start"]for q in read(d.parent/"prepare.json")["neutral"]if q["arm"]==a)
    setting=cfg(i,a,study,source)
    pre=mode=="pre"
    dest=d/(mode+".json")
    assert dest.resolve()==dest
    if dest.is_file():
        r=read(dest)
        assert r["cfg"]==setting
        if pre:restore(d,100,r)
        else:load(h,i,a)
        return
    model.requires_grad_(True).train()
    active=list(model.parameters())
    assert sum(p.numel()for p in active)==SIZES[a]
    opt=torch.optim.Adam(active,lr=LR,foreach=False)
    marks={}
    log=[]
    if not pre:
        first=read(d/"pre.json")
        assert first["cfg"]==setting and len(first["rows"])==110
        saved=restore(d,100,first)
        model.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        assert fingerprint(opt.state_dict())==first["rows"][99]["optimizer"]
        log=first["rows"][:100]
        marks.update(first["marks"])
    for j,k in enumerate(stream(i),1):
        if j<=len(log):continue
        if pre and j>110:break
        ux,known,extra=data[k]
        swapped=((j-1)//128)%2
        opt.zero_grad(set_to_none=True)
        loss,row=objective(model,ux[swapped],known,extra)
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(active,1.,foreach=False,error_if_nonfinite=True)
        if a!="plain"and j==1:
            assert all(p.grad.isfinite().all() and p.grad.abs().sum()>0 for p in model.gate.parameters())
        row["control"]=0 if a=="plain" else round(float(model.gate.weight.grad.norm())*1.e9)
        opt.step()
        check=study["rows"][j-1]
        assert row["pieces"]==check["pieces"]and check["batch"]==k and check["mirror"]==swapped
        assert row["new_pieces"]>0
        row.update(step=j,batch=k,mirror=swapped,norm=round(float(norm)*1.e6))
        if j==1 or 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            watch()
        if not pre and j<=110:assert row==first["rows"][j-1]
        log.append(row)
        if j in (100,512,STEPS):
            marks[str(j)]=snapshot(d,j,dict(step=j,cfg=setting,net=model.state_dict(),
                              opt=opt.state_dict(),log=pin(log)))
            print("PENDULUM",i,a,j,sum(r["new_yes"]for r in log[-32:]),round(time.monotonic()-t,2),flush=True)
    assert len(log)==(110 if pre else STEPS)
    watch()
    save(dest,dict(cfg=setting,rows=log,marks=marks,seconds=time.monotonic()-t,replay=0 if pre else 10))
    if not pre:load(h,i,a)


def phase(h,i,mode):
    assert mode in ("prepare","pre","fit")
    d=place(h,i)
    t=time.monotonic()
    guard(d,t)
    _,record=base(h,i)
    assert any(q["seed"]==i for q in rows("runs","coxswain"))
    data=materials(h,i,d,t,record)
    meta=dict(seed=i,proof=STAMP[i-1],code=code(),parent=pin(record),features=fingerprint(data),
              neutral=parity(h,i,(*data[0][0],*data[0][1:])))
    memo=d/"prepare.json"
    assert memo.resolve()==memo
    if not memo.is_file():save(memo,dict(meta,seconds=time.monotonic()-t))
    assert all(read(memo)[k]==v for k,v in meta.items())
    guard(d,t)
    print("PENDULUM practice",i,meta["features"],round(time.monotonic()-t,1),flush=True)
    if mode=="prepare":return
    for a in TRAIN:fit(h,i,a,mode,data,meta["features"])
    assert fingerprint(data)==meta["features"]
    if mode=="fit":
        runs=[load(h,i,a)[1]["rows"]for a in TRAIN]
        assert len({u[-1]["model"]for u in runs})==len(TRAIN)
        for col in ("n","pieces","mirror","batch","new_n","new_live"):
            assert len({pin([r[col]for r in u])for u in runs})==1
        assert all(v[0]["control"]>0 for v in runs[1:])
        assert len({pin([r["new_pieces"]for r in u])for u in runs})==1
        print("PENDULUM",i,"five verified fits with 10-step restart",flush=True)


if __name__=="__main__":
    setup()
    phase(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
