"""FOURFOLD. Reuse the original 52M reader and material, encode the missing two alternatives."""
from pathlib import Path
from functools import lru_cache
import sys,time,shutil,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import contralto_material as x
import fourfold_cases as course
from fourfold_cases import ARMS,alternate,schedule
from contralto_material import (old,identity,torch,read,save,pin,sha,setup,fingerprint,
                                 extract,verify,fixed,cell)
LOCK=dict(course="41ceb17363ffaa442387521619a08d11258ce12411b0d023c6fcf4844b17779c",
          held="d860879c65dd9bfb3775216ca9554cc36c8919ab2a04de1bfcd35d510695ad47")


def folder(h,i):
    d=h/"v2fourfold29"/str(i)
    assert i in (1,2,3)and h.is_dir()and h.resolve()==h and d.resolve()==d
    assert not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t,extra=0):
    assert time.monotonic()-t<3600 and shutil.disk_usage(d).free>17*2**30+extra
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())+extra<2**30


def code():
    return dict(material=sha(Path(__file__)),cases=sha(Path(course.__file__)),parent=pin(x.code()))


@lru_cache(maxsize=3)
def origin(h,i):
    cfg=x.origin(h,i)
    assert course.audit()==LOCK
    return dict(**{key:cfg[key]for key in ("seed","package","actor","start","basis","engine")},
                parent=pin(cfg),code=code(),data=LOCK)


def lessons(a,i,z):
    assert a=="change"
    return [alternate(i,k,w)for k in old.course(z)for w in range(2)]


def readpart(d,cfg,a,z):
    task=lessons(a,cfg["seed"],z)
    path=d/f"{a}_{z}.pt"
    info=d/f"observed_{a}_{z}.json"
    assert path==path.resolve()and info==info.resolve()
    r=read(info)
    assert r["cfg"]==pin(cfg)and r["text"]==pin(task)and r["arm"]==a and r["block"]==z
    assert sha(path)==r["file"]and path.stat().st_size==r["bytes"]<24*2**20
    data=torch.load(path,map_location="cpu",weights_only=True)
    assert len(data)==len(task)==16 and fingerprint(data)==r["signals"]
    for (x,valid),pack in zip(data,task,strict=True):
        assert x.shape==(*valid.shape,136)and valid.dtype==torch.bool and torch.isfinite(x).all()
        assert valid.sum(1).tolist()==[len(course.words(s))for s,label in pack]
    return data,r


def view(arm):
    assert arm=="change"
    return range(16)


@torch.no_grad()
def cache(h,i):
    d=folder(h,i)
    t=time.monotonic()
    guard(d,t,30*2**20)
    cfg=origin(h,i)
    actor,p=fixed(h,i,cfg)
    y={}
    for z in range(16):
        for a in ("change",):
            t=time.monotonic()
            guard(d,t,30*2**20)
            path=d/f"{a}_{z}.pt"
            receipt=d/f"observed_{a}_{z}.json"
            assert path==path.resolve()and receipt==receipt.resolve()
            if not receipt.exists():
                samples=[];n=m=0
                specs=lessons(a,i,z)
                for block,items in enumerate(specs):
                    lines=[s for s,q in items]
                    b,n0,m0=extract(actor.author,p,lines)
                    if block==0 and not z:verify(actor.author,p,lines,b,n0,m0)
                    samples.append(b)
                    n+=n0;m+=m0
                    guard(d,t,30*2**20)
                if not path.exists():
                    tmp=d/f"{a}_{z}_{os.getpid()}_{time.time_ns()}.part"
                    with tmp.open("xb")as f:
                        torch.save(samples,f)
                        f.flush()
                        os.fsync(f.fileno())
                    assert tmp.stat().st_size<24*2**20
                    tmp.rename(path)
                assert fingerprint(samples)==fingerprint(torch.load(path,map_location="cpu",weights_only=True))
                save(receipt,dict(cfg=pin(cfg),arm=a,block=z,text=pin(specs),signals=fingerprint(samples),
                       file=sha(path),bytes=path.stat().st_size,pieces=n,padded=m,ms=round(1000*(time.monotonic()-t))))
                del samples
            _,row=readpart(d,cfg,a,z)
            y[a,z]=row
            print("FOURFOLD cache",i,a,z,row["pieces"],row["ms"],flush=True)
            guard(d,t)
    assert identity(actor)==cfg["actor"]
    meta=dict(cfg=cfg,parts={a:[y[a,z]for z in view(a)]for a in ("change",)})
    dest=d/"material.json"
    if not dest.exists():save(dest,meta)
    assert read(dest)==meta


def merged(base,other,i,k,w):
    # Preserve the previous observations on all unchanged examples, even if vector
    # padding inside one of the original encoding passes had a rounding effect.
    width=max(len(base[1][0]),len(other[1][0]))
    x=torch.zeros(64,width,136)
    live=torch.zeros(64,width,dtype=torch.bool)
    for j,(z,v) in enumerate((base,other)):
        x[32*j:32*(j+1),:z.shape[1]]=z
        live[32*j:32*(j+1),:z.shape[1]]=v
    assert live[:32].sum()==live[32:].sum()
    pos={}
    labels=torch.arange(32)%2
    for arm in ("rotate","together"):
        for m in (0,1):
            ix=torch.tensor([32*g+j for g,j in schedule(i,k,w,m,arm)])
            q=course.material(i,k,w,m,arm)
            assert len(ix.unique())==32 and [label for _,label in q]==labels.tolist()
            assert live[ix].sum(1).tolist()==[len(course.words(t))for t,_ in q]
            pos[arm,m]=ix
    return x,live,pos


def select(bundle,arm,mirror):
    x,v,ix=bundle
    ids=ix["rotate"if arm=="rotate"else"together",mirror]
    return x.index_select(0,ids),v.index_select(0,ids)


def training(h,i):
    d=folder(h,i)
    ref=x.folder(h,i)
    earlier=x.origin(h,i)
    cfg=origin(h,i)
    proof=read(d/"material.json")
    oldmark=read(ref/"material.json")
    assert cfg==proof["cfg"]and earlier==oldmark["cfg"]and cfg["parent"]==pin(earlier)
    data=[]
    for z in range(16):
        raw,record=x.readpart(ref,earlier,"crossed",z)
        observations,r=readpart(d,cfg,"change",z)
        assert proof["parts"]["change"][z]==r and oldmark["parts"]["crossed"][z]==record
        for j,(base,other)in enumerate(zip(raw,observations,strict=True)):
            k,w=divmod(16*z+j,2)
            assert len(data)==2*k+w
            data.append(merged(base,other,i,k,w))
    assert len(data)==256
    return data,proof


if __name__=="__main__":
    setup()
    assert sys.argv[2]=="cache"
    for s in sys.argv[3:]:cache(Path(sys.argv[1]),int(s))
