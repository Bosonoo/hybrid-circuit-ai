"""ANTIPHON. Store a single frozen observation per distinct isolated command."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import antiphon_cases as cases
import stencil_material as original
import stencil_run as reference
from stencil_material import (torch,pack,identity,source,fingerprint,sha,read,save,pin,setup,ATOL,
                              ref,earlier,reader,observations)

ROOT="v2antiphon29"
STAMP=("eda2fbf1a660c566c87d0792410dcc739b11671e74f4b71ada4ead2d4f997015",
       "889c3edd15e3ea72ccdf6bb4e78c6d8f875bbfd8f2ed3d51d31ea9b814fc4c3a",
       "611fcbc0411116019dcfe4e8b2ebe8c57e80fe20464da40b6906157d37751cc0")


def folder(h,i,a=""):
    assert h.resolve()==h and h.is_dir() and i in (1,2,3) and a in ("",*cases.TRAIN)
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and all(not (q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t,extra=0,limit=7200):
    assert time.monotonic()-t<limit and shutil.disk_usage(d).free>17*2**30+extra
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())+extra<160*2**20


def code():
    return dict(material=sha(Path(__file__)),cases=sha(Path(cases.__file__)),scope=sha(Path(cases.scope.__file__)),
                reference=pin(reference.code()))


def origin(h,i):
    assert pin(cases.audit(i))==STAMP[i-1]
    model=original.origin(h,i)
    d=original.folder(h,i)
    x,y=(reference.recall(d,s)for s in ("exam","repeat"))
    assert x["proof"]==y["proof"]and model==x["proof"]["config"]["cfg"]
    return dict(**model,design_new=STAMP[i-1],proof=x["digest"],wiring=code())


def base(cfg):
    return {k:v for k,v in cfg.items() if k not in ("design_new","proof","wiring")}


def load(h,i,cfg):
    d=folder(h,i)
    note=read(d/"material.json")
    assert note["cfg"]==cfg
    f=d/"practice.pt"
    assert f.resolve()==f and note["file"]==sha(f)
    data=torch.load(f,map_location="cpu",weights_only=True)
    assert note["features"]==fingerprint(data)
    x,valid,index=data
    unique=list(dict.fromkeys(cases.training(i)))
    assert x.shape==(*valid.shape,136) and len(x)==len(unique) and torch.isfinite(x).all()
    assert not x[:,:,39].count_nonzero() and valid.dtype==torch.bool and len(index)==4096
    assert valid.sum(1).tolist()==[len(cases.words(s))for s in unique]
    assert [unique[j]for j in index.tolist()]==list(cases.training(i))
    assert note["words"]==int(valid.sum()) and note["text"]==pin(unique)
    assert note["instances"]==int(valid[index].sum())
    return data,note


@torch.no_grad()
def cache(h,i):
    t=time.monotonic()
    cfg=origin(h,i)
    d=folder(h,i)
    guard(d,t,24*2**20)
    f=d/"practice.pt"
    dest=d/"material.json"
    assert f.resolve()==f and dest.resolve()==dest
    if not dest.exists():
        author,seal=source.load(h,i,"joint")
        assert identity(author)==cfg["actor"] and seal["sha"]==cfg["file"]
        prefix,eye=reader(h,i,base(cfg))
        frozen=fingerprint((prefix.state_dict(),eye.state_dict()))
        assert frozen==reference.recall(original.folder(h,i),"exam")["proof"]["observer"]
        strings=cases.training(i)
        unique=list(dict.fromkeys(strings))
        doc=pack(author.author,strings)
        assert pin(strings)==doc["text"] and doc["ids"].size(0)==len(unique)
        bench,n,pad=ref.observe.extract(author.author,eye.project,unique[:32])
        ref.observe.verify(author.author,eye.project,unique[:32],bench,n,pad)
        xs=[]
        for j,take in enumerate(torch.arange(len(unique)).split(32)):
            sig,_,mask=observations(prefix,eye,doc,take)
            if j==0:
                width=bench[1].size(1)
                gap=float((sig[:,:width]-bench[0]).abs().max())
                assert gap<=ATOL and torch.equal(mask[:,:width],bench[1])and not mask[:,width:].any()
            xs.append(sig)
            if j%12==0:
                guard(d,t,24*2**20)
                print("ANTIPHON",i,"sensor",j,round(time.monotonic()-t,1),flush=True)
        tensors=(torch.cat(xs),doc["site"]>0,doc["index"])
        assert identity(author)==cfg["actor"]and frozen==fingerprint((prefix.state_dict(),eye.state_dict()))
        if not f.exists():save(f,tensors)
        assert fingerprint(torch.load(f,map_location="cpu",weights_only=True))==fingerprint(tensors)
        note=dict(cfg=cfg,text=pin(unique),features=fingerprint(tensors),file=sha(f),
                  words=int(tensors[1].sum()),padded=tensors[1].numel(),tokens=int(doc["lengths"].sum()),
                  instances=int(tensors[1][doc["index"]].sum()),pieces=int(doc["lengths"][doc["index"]].sum()),
                  maximum=int(doc["lengths"].max()),delta=gap,seconds=time.monotonic()-t)
        save(dest,note)
    _,receipt=load(h,i,cfg)
    guard(d,t)
    print("ANTIPHON",i,receipt["words"],receipt["tokens"],pin(receipt),flush=True)


if __name__=="__main__":
    setup()
    cache(Path(sys.argv[1]),int(sys.argv[2]))
