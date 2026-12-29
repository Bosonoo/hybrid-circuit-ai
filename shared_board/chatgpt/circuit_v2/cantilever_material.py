"""CANTILEVER. Freeze command, source and address exercises on the same word contacts."""
from pathlib import Path
from functools import lru_cache
import sys,time,os,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import contralto_material as bridge
import truss_fit as ref
import seesaw_cell as cell
from contralto_material import old,fixed,extract,verify,identity
from truss_fit import (Floor,previous,torch,fingerprint,pin,read,save,sha,setup)
ROOT="v2cantilever29"
ARMS=("sweep","sweepcov","middle","middlecov")
MODES=("direct","original","control",*ARMS)


def place(h,i,a=""):
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)and a in ("",*ARMS)
    d=h/ROOT/str(i)/a
    assert d==d.resolve()and not any((v/".git").exists()for v in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t,extra=0):
    assert time.monotonic()-t<=3600 and shutil.disk_usage(h).free>=17*2**30+extra
    for d in (h/ROOT).iterdir():
        assert sum(q.stat().st_size for q in d.rglob("*")if q.is_file())+extra<2**30


def code():
    return dict(truss=pin(ref.code()),material=sha(Path(__file__)),sensor=sha(Path(bridge.__file__)),
               vocative=pin(old.code()),readout=sha(Path(cell.__file__)))


@lru_cache(maxsize=3)
def examples(i):
    base,keys,flip=previous.base.old.learning(i)
    c=previous.base
    extra=[c.task.extra(i,k,r)for k,r in enumerate(base)]
    assert pin(base)==c.old.source.COURSE[i-1]and pin(flip)==c.old.ALT[i-1]
    assert pin(keys)==c.old.source.KEYS[i-1]and pin(extra)==c.PRAC[i-1]
    def lines(packet):return [x[0]for row in packet for x in row[-1]]
    return [(lines(a),lines(b),[x[0]for x in more])for a,b,more in zip(base,flip,extra,strict=True)]


def pack(i,z):
    return [sentences for k in old.course(z)for sentences in examples(i)[k]]


@lru_cache(maxsize=1)
def origin(h,i):
    x=read(old.folder(h,i)/"teaching.json")
    assert x["cfg"]==old.origin(h,i)
    r=x["cfg"]["check"]
    _,proof=ref.load(h,i,"close")
    assert proof["cfg"]["initial"]==r["origin"]
    return dict(seed=i,earlier=pin(x),actor=r["author"],package=r["package"],basis=r["project"],
            start=r["origin"],raw=pin(proof["cfg"]),proof=proof["mark"]["file"],text=pin(examples(i)),
            code=code(),engine=str(torch.__version__))


def readpart(d,cfg,z):
    spec=pack(cfg["seed"],z)
    path=d/f"part{z}.pt"
    r=read(d/f"part{z}.json")
    assert r["parent"]==pin(cfg)and r["part"]==z and r["text"]==pin(spec)
    assert path==path.resolve()and path.stat().st_size==r["bytes"]<32*2**20 and sha(path)==r["file"]
    samples=torch.load(path,map_location="cpu",weights_only=True)
    assert fingerprint(samples)==r["signals"]and len(samples)==len(spec)==24
    for (x,v),lines in zip(samples,spec,strict=True):
        assert x.shape==(*v.shape,136)and v.size(0)==32 and torch.isfinite(x).all()
        assert v.sum(1).tolist()==[len(old.cell.decks.WORD.findall(s))for s in lines]
    return samples,r


@torch.no_grad()
def cache(h,i):
    d=place(h,i)
    cfg=origin(h,i)
    actor,p=fixed(h,i,cfg)
    records=[]
    for z in range(16):
        t=time.monotonic()
        guard(h,t,34*2**20)
        path=d/f"part{z}.pt"
        note=d/f"part{z}.json"
        assert path==path.resolve()and note==note.resolve()
        if not note.exists():
            samples=[]
            n=w=0
            for j,lines in enumerate(pack(i,z)):
                pair,k,r=extract(actor.author,p,lines)
                if z==0 and j<3:verify(actor.author,p,lines,pair,k,r)
                samples.append(pair)
                n+=k
                w+=r
                guard(h,t,34*2**20)
            if not path.exists():
                tmp=d/f"part{z}_{os.getpid()}_{time.time_ns()}.part"
                with tmp.open("xb")as fp:
                    torch.save(samples,fp)
                    fp.flush()
                    os.fsync(fp.fileno())
                assert tmp.stat().st_size<32*2**20
                tmp.rename(path)
            stamp=fingerprint(samples)
            assert fingerprint(torch.load(path,map_location="cpu",weights_only=True))==stamp
            save(note,dict(parent=pin(cfg),part=z,file=sha(path),bytes=path.stat().st_size,
                  text=pin(pack(i,z)),signals=stamp,n=n,padded=w,ms=round(1000*(time.monotonic()-t))))
            del samples
        samples,r=readpart(d,cfg,z)
        records.append(r)
        del samples
        guard(h,t)
        print("CANTILEVER",i,z,r["n"],r["ms"],flush=True)
    assert identity(actor)==cfg["actor"]
    record=dict(cfg=cfg,parts=records)
    dest=d/"material.json"
    if not dest.exists():save(dest,record)
    assert read(dest)==record


def paired(obs,pair):
    x,_,valid=obs
    y,v=pair
    assert torch.equal(valid,v)and x.shape==y.shape
    assert torch.equal(x[:,:,:39],y[:,:,:39])and not y[:,:,39].any()
    return x,y[:,:,40:],valid


def mapped(obs,arm):
    x,mid,v=obs
    assert arm in ARMS
    tail=mid if arm.startswith("middle")else old.cell.rms(x[:,:,40:],v)
    assert tail.size(-1)==96
    return torch.cat((x[:,:,:40],tail),-1),None,v


@torch.no_grad()
def material(h,out,i):
    t=time.monotonic()
    d=place(h,i)
    cfg=origin(h,i)
    meta=read(d/"material.json")
    assert cfg==meta["cfg"]and len(meta["parts"])==16
    teach=read(old.folder(h,i)/"teaching.json")
    assert pin(teach)==cfg["earlier"]
    floor=Floor(h,out,i)
    packets,info=previous.packets(h,i,floor,t)
    _,raw=ref.load(h,i,"close")
    assert all(raw["cfg"][k]==v for k,v in info.items()if k not in ("pieces","order"))
    assert raw["cfg"]["pieces"]==info["pieces"]*4 and fingerprint(packets)==info["material"]
    del floor
    for z in range(16):
        samples,r=readpart(d,cfg,z)
        assert r==meta["parts"][z]
        blocks,receipt=old.validated(old.folder(h,i),teach["cfg"],z)
        assert receipt==teach["parts"][z]
        checked=old.pack(i,z)
        for j,k in enumerate(old.course(z)):
            routes,more=packets[k]
            combined=[]
            for lesson,pair in zip(routes,samples[j*3:j*3+3],strict=True):
                combined.append((paired(lesson[0],pair),*lesson[1:]))
            # Only views 1 and 2 ever enter Balanced. Position 0 stays unused.
            views=[torch.empty(0)]
            for z0,(obs,goal) in enumerate(more[1:]):
                block=blocks[2*j+z0]
                q,_,valid=old.observed(block,"middle")
                assert goal.tolist()==[l for _,l in checked[2*j+z0]]
                views.append((paired(obs,(q,valid)),goal))
            packets[k]=(combined,views)
        del blocks,samples
        guard(h,t)
    info.update(extract=pin(meta),raw_material=info["material"],material=fingerprint(packets),
                pieces=4*info["pieces"],order=pin(ref.stream(i)*4))
    return packets,info


if __name__=="__main__":
    setup()
    assert sys.argv[3]=="cache"
    for v in sys.argv[4:]:cache(Path(sys.argv[1]),int(v))
