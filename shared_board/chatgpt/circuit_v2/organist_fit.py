"""ORGANIST. Same decision reader and lessons except two independently crossed phrasing changes."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import coxswain_fit as parent
import organist_cases as cases
import handover_fit as prior_fit
import scrutineer_counts as verify
import tack_fit as prior
from tack_fit import base,guard,restore,both
from coxswain_fit import (old,cell,Floor,PARAMS,stream,torch,STEPS,snapshot,checkpoint,
                           fingerprint,pin,sha,read,save,setup)
from organist_cases import ARMS,TRAIN

STAMP=["bfb39ac9b1d61767aa9db0a82fe7714dda1a8dc63488ceae2575da4e6fa0a9ef",
       "c192abd1704e163c16a55d5ed01f4d8d1102c7c4c62198f55287658de0046b87",
       "89728fdce3d8f70df15e6556b816a765386be6e9752baeed09590d89e416ab78"]
ROOT="v2organist29"
LR=prior.LR


def code():
    return dict(pretrain=pin(prior_fit.code()),fit=sha(Path(__file__)),cases=sha(Path(cases.__file__)),
        history=sha(Path(cases.before.__file__)),transfer=sha(Path(prior.__file__)))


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
        extras=[old.pack(floor,*zip(*cases.practice(i,a)[k],strict=True),after)for a in TRAIN]
        for x in extras:
            assert torch.equal(inputs[2][1],x[1])
            assert all(torch.equal(x[l],extras[0][l])for l in (1,2,3))
            assert torch.equal(x[0][2],extras[0][0][2])
        result.append((inputs[:2],extras))
        if k%32==0:
            guard(d,t)
            print("ORGANIST contacts",i,k,round(time.monotonic()-t,1),flush=True)
    assert floor.digest()==header["author"]["weights"]
    guard(d,t)
    return result


def cfg(i,a,record,source):
    return dict(seed=i,arm=a,n=PARAMS,design=STAMP[i-1],prior=pin(record),parent=record["mark"]["file"],
                init=record["rows"][-1]["writer"],data=source,steps=STEPS,rate=LR,clip=1,
                order=pin(stream(i)),code=code(),engine=str(torch.__version__))


def load(h,i,a):
    assert a in ARMS
    model,parent_record=base(h,i)
    if a=="direct":return model,parent_record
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
    assert sum(p.numel()for p in active)==7047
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
        ux,extras=data[k]
        swapped=((j-1)//128)%2
        opt.zero_grad(set_to_none=True)
        loss,row=both(model,ux[swapped],extras[TRAIN.index(a)])
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(active,1.,foreach=False,error_if_nonfinite=True)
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
            print("ORGANIST",i,a,j,sum(r["new_yes"]for r in log[-32:]),round(time.monotonic()-t,2),flush=True)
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
    assert any(q["seed"]==i and q["exam"]==q["repeat"]for q in verify.rows("runs","scrutineer"))
    data=materials(h,i,d,t,record)
    meta=dict(seed=i,proof=STAMP[i-1],code=code(),parent=pin(record),features=fingerprint(data))
    memo=d/"prepare.json"
    assert memo.resolve()==memo
    if not memo.is_file():save(memo,dict(meta,seconds=time.monotonic()-t))
    assert all(read(memo)[k]==v for k,v in meta.items())
    guard(d,t)
    print("ORGANIST practice",i,meta["features"],round(time.monotonic()-t,1),flush=True)
    if mode=="prepare":return
    for a in TRAIN:fit(h,i,a,mode,data,meta["features"])
    assert fingerprint(data)==meta["features"]
    if mode=="fit":
        runs=[load(h,i,a)[1]["rows"]for a in TRAIN]
        assert len({u[-1]["model"]for u in runs})==4
        for col in ("n","pieces","mirror","batch","new_n","new_live"):
            assert len({pin([r[col]for r in u])for u in runs})==1
        assert runs[0]==prior_fit.load(h,i,"complete")[1]["rows"]
        assert len({pin([r["new_pieces"]for r in u])for u in runs})==1
        print("ORGANIST",i,"four verified fits with 10-step restart",flush=True)


if __name__=="__main__":
    setup()
    phase(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
