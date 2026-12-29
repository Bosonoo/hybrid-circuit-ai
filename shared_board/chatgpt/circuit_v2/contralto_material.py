"""CONTRALTO. Private teaching cache of sixth-layer voltage observations."""
from pathlib import Path
import sys,time,shutil,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from functools import lru_cache
import contralto_cases as course
import vocative_material as old
from vocative_material import cell,folder as parent,src,identity,torch,read,save,pin,sha,setup,basis,fingerprint
from vocative_cell import align,pad,rms,routed,voltage
from contralto_cases import ARMS,batch
LOCK=dict(course="7e1154ece93c96995b441cefa830bd89c7888e6dc610049ce8624b1ef7f972e3",
          held="e5bf621149fa4f66184dea928e2049bebd549c5644cd153881bf32120a9217e9",
          variants=52,families=10)


def folder(h,i):
    d=h/"v2contralto29"/str(i)
    assert h.is_dir()and i in (1,2,3)and h.resolve()==h and d==d.resolve()
    assert not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t,extra=0):
    assert time.monotonic()-t<3600 and shutil.disk_usage(d).free>17*2**30+extra
    assert sum(q.stat().st_size for q in d.rglob("*")if q.is_file())+extra<2**31


def code():
    return dict(material=sha(Path(__file__)),cases=sha(Path(course.__file__)),
             earlier=sha(Path(old.__file__)),tap=sha(Path(cell.__file__)),
             wording=sha(Path(course.old.__file__)),challenge=sha(Path(course.other.__file__)))


@lru_cache(maxsize=1)
def origin(h,i):
    rec=read(parent(h,i)/"teaching.json")
    assert rec["cfg"]==old.origin(h,i)
    assert course.audit()==LOCK
    meta=rec["cfg"]["check"]
    return dict(seed=i,earlier=pin(rec),code=code(),data=LOCK,package=meta["package"],
               actor=meta["author"],start=meta["origin"],basis=meta["project"],engine=str(torch.__version__))


def fixed(h,i,cfg):
    actor,r=src.load(h,i,"joint")
    p=basis()
    assert identity(actor)==cfg["actor"]and r["sha"]==cfg["package"]and fingerprint(p)==cfg["basis"]
    return actor,p


class Done(Exception):pass


@torch.no_grad()
def extract(author,p,lines):
    raw,pos=zip(*(align(author.lex,t)for t in lines),strict=True)
    x=pad(raw,max(map(len,raw)))
    where=pad(pos,max(map(len,pos)))
    body,_,valid=author.surface.lines(lines)
    assert torch.equal(valid,where>0)
    core=author.net.writer
    out=[]
    def hook(layer,args,y):
        out.append(y[0])
        raise Done
    handle=core.base.layers[5].register_forward_hook(hook)
    try:
        with routed(author.net,"slow"):
            voltage(core,x,torch.zeros(*x.shape,640),12)
    except Done:pass
    finally:handle.remove()
    middle,=out
    assert middle.shape==(*x.shape,640)
    z=middle.gather(1,where[:,:,None].expand(-1,-1,640))
    features=torch.cat((body,body.new_zeros(*valid.shape,1),rms(z@p,valid)),2)
    return (features,valid),sum(map(len,raw)),x.numel()


def verify(author,p,lines,q,n,m):
    ref,pieces,padded=cell.extract(author,p,lines)
    z,_,v=cell.observed(ref,"middle")
    assert (n,m)==(pieces,padded)
    assert torch.equal(v,q[1])and torch.equal(z,q[0])
    return fingerprint((z,v))


def lessons(a,i,z):
    return [batch(i,k,w,a)for k in old.course(z)for w in range(2)]


def readpart(d,cfg,a,z):
    task=lessons(a,cfg["seed"],z)
    path=d/f"{a}_{z}.pt"
    info=d/f"{a}_{z}.json"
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
    assert arm in ARMS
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
        for a in ARMS:
            t=time.monotonic()
            guard(d,t,30*2**20)
            path=d/f"{a}_{z}.pt"
            receipt=d/f"{a}_{z}.json"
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
            print("CONTRALTO cache",i,a,z,row["pieces"],row["ms"],flush=True)
            guard(d,t)
    assert identity(actor)==cfg["actor"]
    meta=dict(cfg=cfg,parts={a:[y[a,z]for z in view(a)]for a in ARMS})
    dest=d/"material.json"
    if not dest.exists():save(dest,meta)
    assert read(dest)==meta


def training(h,i,a):
    d=folder(h,i)
    cfg=origin(h,i)
    proof=read(d/"material.json")
    assert cfg==proof["cfg"]
    data=[]
    for z in view(a):
        observations,r=readpart(d,cfg,a,z)
        assert proof["parts"][a][z]==r
        for b,pack in zip(observations,lessons(a,i,z),strict=True):
            data.append((b,torch.tensor([label for _,label in pack])))
    assert len(data)==256
    return data,proof


if __name__=="__main__":
    setup()
    assert sys.argv[2]=="cache"
    for s in sys.argv[3:]:cache(Path(sys.argv[1]),int(s))
