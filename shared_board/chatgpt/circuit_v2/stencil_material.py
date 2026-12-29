"""STENCIL. Verified native owner contacts, with no label or speaker ID in the input."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midpoint_material as ref
import stencil_cases as cases
import duologue_fit as earlier
from midpoint_cell import Prefix,Reader,ATOL
from midpoint_material import torch,pack,identity,source,fingerprint,sha,read,save,pin,setup

ROOT="v2stencil29"
STAMP=("4b345fb3e795ce977aa0d82b3b3e00b9515900c536ac6858a311993d1caaa304",
       "e3f0314b5c452a991197ead2adbf643487e616e7ea1cf36c2918863af3df7474",
       "eb959c286363f1093385ad8f369e40350cf594a81a4679a4676a7b02c1be3809")


def folder(h,i,a=""):
    assert h.resolve()==h and h.is_dir() and i in (1,2,3) and a in ("",*cases.TRAIN)
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and all(not (q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t,extra=0,limit=7200):
    assert time.monotonic()-t<limit and shutil.disk_usage(d).free>17*2**30+extra
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())+extra<256*2**20


def code():
    return dict(material=sha(Path(__file__)),cases=sha(Path(cases.__file__)),glossary=sha(Path(cases.old.__file__)),
                reference=pin(ref.code()),sensor=sha(Path(sys.modules[Prefix.__module__].__file__)),
                parent=pin(earlier.code()))


def origin(h,i):
    stamp=pin(cases.audit(i))
    assert stamp==STAMP[i-1]
    model,r=earlier.load(h,i,"together")
    meta=ref.ready(h,i)
    previous=read(earlier.place(h,i)/"material.json")
    assert all(meta[k]==previous["cfg"][k] for k in ("actor","basis","package"))
    assert r["cfg"]["extract"]==pin(previous) and r["cfg"]["initial"]==meta["head"]
    assert r["rows"][-1]["model"]==fingerprint(model.state_dict()) and r["replay"]==10
    return dict(seed=i,design=stamp,scripts=code(),source=pin(meta),engine=str(torch.__version__),
         actor=meta["actor"],file=meta["package"],base=r["mark"]["file"],initial=r["rows"][-1]["model"])


def reader(h,i,cfg):
    meta=ref.ready(h,i)
    assert pin(meta)==cfg["source"] and meta["actor"]==cfg["actor"]
    provider=ref.obtain(ref.folder(h,i),"provider",meta)
    prefix=Prefix(provider)
    eye=Reader(i,prefix,provider,"fixed").requires_grad_(False).eval()
    return prefix,eye


def observations(prefix,eye,packet,take):
    ids=packet["ids"][take]
    return eye.features(prefix(ids),ids.eq(0).unsqueeze(-1),packet["site"][take],packet["body"][take])


def load(h,i,cfg):
    d=folder(h,i)
    note=read(d/"material.json")
    assert note["cfg"]==cfg
    f=d/"practice.pt"
    assert f.resolve()==f and note["file"]==sha(f)
    x,valid=torch.load(f,map_location="cpu",weights_only=True)
    assert note["features"]==fingerprint((x,valid))
    assert x.shape==(*valid.shape,136) and len(x)==2048 and torch.isfinite(x).all()
    assert valid.dtype==torch.bool and not x[:,:,39].count_nonzero()
    assert valid.sum(1).tolist()==[len(cases.words(s)) for s in cases.practice(i)]
    assert note["words"]==int(valid.sum()) and note["text"]==pin(cases.practice(i))
    return list(zip(x.split(16),valid.split(16),strict=True)),note


@torch.no_grad()
def cache(h,i):
    start=time.monotonic()
    d=folder(h,i)
    guard(d,start,64*2**20)
    cfg=origin(h,i)
    if (d/"material.json").exists():
        load(h,i,cfg)
        return
    author,seal=source.load(h,i,"joint")
    assert identity(author)==cfg["actor"] and seal["sha"]==cfg["file"]
    prefix,eye=reader(h,i,cfg)
    strings=cases.practice(i)
    doc=pack(author.author,strings)
    assert torch.equal(doc["index"],torch.arange(2048))
    bench,n,pad=ref.observe.extract(author.author,eye.project,strings[:32])
    ref.observe.verify(author.author,eye.project,strings[:32],bench,n,pad)
    assert identity(author)==cfg["actor"]
    del author
    xs=[]
    for j,take in enumerate(doc["index"].split(32)):
        sig,_,mask=observations(prefix,eye,doc,take)
        if j==0:
            width=bench[1].size(1)
            gap=float((sig[:,:width]-bench[0]).abs().max())
            assert gap<=ATOL and torch.equal(mask[:,:width],bench[1]) and not mask[:,width:].any()
        xs.append(sig)
        if j%16==0:
            guard(d,start,64*2**20)
            print("STENCIL",i,"sensor",j,gap,round(time.monotonic()-start,1),flush=True)
    data=(torch.cat(xs),doc["site"]>0)
    f=d/"practice.pt"
    assert f.resolve()==f
    guard(d,start,64*2**20)
    if not f.exists():save(f,data)
    assert fingerprint(torch.load(f,map_location="cpu",weights_only=True))==fingerprint(data)
    note=dict(cfg=cfg,text=doc["text"],features=fingerprint(data),file=sha(f),tokens=int(doc["lengths"].sum()),
              words=int(data[1].sum()),delta=gap,seconds=time.monotonic()-start)
    save(d/"material.json",note)
    assert load(h,i,cfg)[1]==note
    guard(d,start)
    print("STENCIL practice",i,pin(note),note["words"],note["tokens"],round(note["seconds"],1),flush=True)


if __name__=="__main__":
    setup()
    cache(Path(sys.argv[1]),int(sys.argv[2]))
