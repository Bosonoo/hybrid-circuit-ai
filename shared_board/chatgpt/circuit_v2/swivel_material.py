"""SWIVEL. Exchange only the attribution and store the frozen electrical contacts."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import swivel_cases as cases
import stencil_material as original
import stencil_run as reference
from stencil_material import (torch,pack,identity,source,fingerprint,sha,read,save,pin,setup,ATOL,
                              ref,earlier,reader,observations)

ROOT="v2swivel29"
STAMP=("1dba0aaee9994a0787ccb06b6447e3dbe39b72da26fd574eb1c8701a1b451656",
       "9e0653be4ea46537b66d9dfb8459ad30d88a73807a7040702719f149083e301d",
       "492f79af4ce497d0a9fd156792a38874795f8d023606b4e22f440c272bdf8905")


def folder(h,i,a=""):
    assert h.resolve()==h and h.is_dir() and i in (1,2,3) and a in ("",*cases.TRAIN)
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and all(not (q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t,extra=0,limit=7200):
    assert time.monotonic()-t<limit and shutil.disk_usage(d).free>17*2**30+extra
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())+extra<240*2**20


def code():
    return dict(material=sha(Path(__file__)),cases=sha(Path(cases.__file__)),reference=pin(reference.code()))


def origin(h,i):
    assert pin(cases.audit(i))==STAMP[i-1]
    model=original.origin(h,i)
    d=original.folder(h,i)
    x,y=(reference.recall(d,s)for s in ("exam","repeat"))
    assert x["proof"]==y["proof"]and model==x["proof"]["config"]["cfg"]
    return dict(**model,design_new=STAMP[i-1],proof=x["digest"],wiring=code())


def base(cfg):
    return {k:v for k,v in cfg.items() if k not in ("design_new","proof","wiring")}


def load(h,i,cfg,a):
    assert a in cases.TRAIN
    d=folder(h,i,a)
    note=read(d/"material.json")
    assert note["cfg"]==cfg and note["arm"]==a
    f=d/"practice.pt"
    assert f.resolve()==f and note["file"]==sha(f)
    x,valid=torch.load(f,map_location="cpu",weights_only=True)
    assert note["features"]==fingerprint((x,valid))
    assert x.shape==(*valid.shape,136) and len(x)==2048 and torch.isfinite(x).all()
    seq=cases.practice(i,a)
    assert valid.dtype==torch.bool and not x[:,:,39].count_nonzero()
    assert valid.sum(1).tolist()==[len(cases.words(s))for s in seq]
    assert note["words"]==int(valid.sum()) and note["text"]==pin(seq)
    return list(zip(x.split(16),valid.split(16),strict=True)),note


@torch.no_grad()
def cache(h,i):
    t=time.monotonic()
    cfg=origin(h,i)
    parent=base(cfg)
    home=folder(h,i)
    guard(home,t,16*2**20)
    author,seal=source.load(h,i,"joint")
    assert identity(author)==cfg["actor"] and seal["sha"]==cfg["file"]
    prefix,eye=reader(h,i,parent)
    frozen=fingerprint((prefix.state_dict(),eye.state_dict()))
    assert frozen==reference.recall(original.folder(h,i),"exam")["proof"]["observer"]
    wordcounts=[]
    for a in cases.TRAIN:
        d=folder(h,i,a)
        f=d/"practice.pt"
        dest=d/"material.json"
        assert f.resolve()==f and dest.resolve()==dest
        if not dest.exists():
            guard(home,t,64*2**20)
            start=time.monotonic()
            strings=cases.practice(i,a)
            doc=pack(author.author,strings)
            assert torch.equal(doc["index"],torch.arange(2048))
            bench,n,pad=ref.observe.extract(author.author,eye.project,strings[:32])
            ref.observe.verify(author.author,eye.project,strings[:32],bench,n,pad)
            xs=[]
            for j,take in enumerate(doc["index"].split(32)):
                sig,_,mask=observations(prefix,eye,doc,take)
                if j==0:
                    width=bench[1].size(1)
                    gap=float((sig[:,:width]-bench[0]).abs().max())
                    assert gap<=ATOL and torch.equal(mask[:,:width],bench[1]) and not mask[:,width:].any()
                xs.append(sig)
                if j%16==0:
                    guard(home,t,64*2**20)
                    print("SWIVEL",i,a,"sensor",j,round(time.monotonic()-start,1),flush=True)
            tensors=(torch.cat(xs),doc["site"]>0)
            if not f.exists():save(f,tensors)
            assert fingerprint(torch.load(f,map_location="cpu",weights_only=True))==fingerprint(tensors)
            note=dict(cfg=cfg,arm=a,text=doc["text"],features=fingerprint(tensors),file=sha(f),
                      words=int(tensors[1].sum()),padded=tensors[1].numel(),tokens=int(doc["lengths"].sum()),
                      maximum=int(doc["lengths"].max()),delta=gap,seconds=time.monotonic()-start)
            save(dest,note)
            del doc,xs,tensors
        dataset,receipt=load(h,i,cfg,a)
        wordcounts.append(pin([z[1].sum(1).tolist()for z in dataset]))
        print("SWIVEL practice",i,a,receipt["words"],receipt["tokens"],pin(receipt),flush=True)
        del dataset
    prior,_=original.load(h,i,parent)
    assert set(wordcounts)=={pin([z[1].sum(1).tolist()for z in prior])}
    assert identity(author)==cfg["actor"]and frozen==fingerprint((prefix.state_dict(),eye.state_dict()))
    guard(home,t)


if __name__=="__main__":
    setup()
    cache(Path(sys.argv[1]),int(sys.argv[2]))
