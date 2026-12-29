"""TACK. Continue the same Direct decision path from the same frozen checksums."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import coxswain_fit as parent
import tack_cases as cases
from coxswain_fit import (old,cell,Floor,PARAMS,stream,torch,STEPS,snapshot,checkpoint,
                           fingerprint,pin,sha,read,save,setup)
from tack_cases import ARMS,TRAIN

STAMP=["67bc371f22e000ae7ae95a1a43092598635f1b797ebb7bbef1569b8894a595f6","ce24559bc30b9bebc8bf484e661878efaebeccae12975378eae5501328218348","87daab49385d7ee5592e5d77ed0e65ec566cbec3010f0965bde001edf2168c43"]
ROOT="v2tack29"
LR=.001


def code():
    return dict(pretrain=pin(parent.code()),fit=sha(Path(__file__)),cases=sha(Path(cases.__file__)),
        history=sha(Path(cases.trace.__file__)))


def place(h,i,a=""):
    assert i in (1,2,3)and a in ("",*TRAIN) and h.is_dir() and h.resolve()==h
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and all(not(p/".git").exists() for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(d,t,extra=0):
    assert time.monotonic()-t<3600 and shutil.disk_usage(d).free>17*2**30+extra
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())+extra<256*2**20


def base(h,i):
    m,r=parent.load(h,i,"direct")
    assert r["cfg"]["n"]==PARAMS==7047 and r["replay"]==10
    assert r["rows"][-1]["writer"]==fingerprint(m.state_dict())
    return m,r


@torch.no_grad()
def materials(h,i,d,t,record):
    """Build in RAM only. Verify the old two exercise packs independently."""
    floor=Floor(h,h/"v2inlet27",i)
    assert pin(cases.audit(i))==STAMP[i-1]
    reference,header=parent.packets(h,i,floor,t)
    assert all(record["cfg"][k]==v for k,v in header.items())
    earlier=cases.learning(i)[0]
    result=[]
    for k,(inputs,ex,questions)in enumerate(zip(reference,earlier,cases.practice(i),strict=True)):
        after=floor.deposit([r[0]for r in ex])[-1].repeat_interleave(4,0)
        more={a:old.pack(floor,*zip(*questions[a],strict=True),after) for a in TRAIN}
        assert fingerprint(more["repeat"])==fingerprint(inputs[2])
        assert all(torch.equal(x,y)for x,y in zip(more["parallel"][1:],more["cross"][1:],strict=True))
        assert torch.equal(more["parallel"][0][2],more["cross"][0][2])
        result.append((inputs[:2],more))
        if k%32==0:
            guard(d,t)
            print("TACK contacts",i,k,round(time.monotonic()-t,1),flush=True)
    assert floor.digest()==header["author"]["weights"]
    guard(d,t)
    return result


def cfg(i,a,record,source):
    return dict(seed=i,arm=a,n=PARAMS,design=STAMP[i-1],prior=pin(record),parent=record["mark"]["file"],
                init=record["rows"][-1]["writer"],data=source,steps=STEPS,rate=LR,clip=1,
                order=pin(stream(i)),code=code(),engine=str(torch.__version__))


def restore(d,j,note):
    x=checkpoint(d,j,note["cfg"],note["marks"][str(j)])
    assert x["step"]==j and x["log"]==pin(note["rows"][:j])
    for key,f in (("net","model"),("opt","optimizer")):
        assert fingerprint(x[key])==note["rows"][j-1][f]
    return x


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


def both(m,u,v):
    one,left=cell.lesson(m,u)
    two,right=cell.lesson(m,v)
    loss=(one+two)/2
    row=dict(left)
    for k,v in right.items():row["new_"+k]=v
    row["total"]=round(float(loss.detach())*1.e6)
    return loss,row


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
    opt=torch.optim.Adam(model.parameters(),lr=LR,foreach=False)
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
        loss,row=both(model,ux[swapped],extras[a])
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        check=study["rows"][j-1]
        assert row["pieces"]==check["pieces"]and check["batch"]==k and check["mirror"]==swapped
        if a=="repeat":assert row["new_pieces"]==check["terms"]
        row.update(step=j,batch=k,mirror=swapped,norm=round(float(norm)*1.e6))
        if j==1 or 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            watch()
        if not pre and j<=110:assert row==first["rows"][j-1]
        log.append(row)
        if j in (100,512,STEPS):
            marks[str(j)]=snapshot(d,j,dict(step=j,cfg=setting,net=model.state_dict(),
                              opt=opt.state_dict(),log=pin(log)))
            print("TACK",i,a,j,sum(r["new_yes"]for r in log[-32:]),round(time.monotonic()-t,2),flush=True)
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
    data=materials(h,i,d,t,record)
    meta=dict(seed=i,proof=STAMP[i-1],code=code(),parent=pin(record),features=fingerprint(data))
    memo=d/"prepare.json"
    assert memo.resolve()==memo
    if not memo.is_file():save(memo,dict(meta,seconds=time.monotonic()-t))
    assert all(read(memo)[k]==v for k,v in meta.items())
    guard(d,t)
    print("TACK practice",i,meta["features"],round(time.monotonic()-t,1),flush=True)
    if mode=="prepare":return
    for a in TRAIN:fit(h,i,a,mode,data,meta["features"])
    assert fingerprint(data)==meta["features"]
    if mode=="fit":
        runs=[load(h,i,a)[1]["rows"]for a in TRAIN]
        assert len({u[-1]["model"]for u in runs})==3
        for col in ("n","pieces","mirror","batch","new_n","new_live"):
            assert len({pin([r[col]for r in u])for u in runs})==1
        assert len({pin([r["new_pieces"]for r in u])for u in runs[1:]})==1
        print("TACK",i,"three verified fits with 10-step restart",flush=True)


if __name__=="__main__":
    setup()
    phase(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
