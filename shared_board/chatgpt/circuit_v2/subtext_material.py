"""SUBTEXT. Encode only revised lessons with the same 52M writer and sixth-layer tap."""
from pathlib import Path
from functools import lru_cache
import sys,time,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import subtext_cases as course
from subtext_cases import TRAIN,batch
import fourfold_material as x
from fourfold_material import (identity,torch,read,save,pin,sha,setup,fingerprint,guard,
                                 extract,verify,fixed)

TEST="c8bc548da79694682caa9a297ed317cdaba9f619971bbb89ced66ecb87fc309d"
LOCK=(
 ("194e13aefef0754adea83c1c7ef475fa4ef8e86d71522b526ee8919a4ba5b3d1",
  "ed2cc358d662fee2ee3c9b753fc33295651f8ee5b842e603a400af7dac75c1ac",
  "35f5ca4913c04e235ba1ce6d19b7ac60f086e5cc71a44b79a8df0b75a76994cf"),
 ("514a7fa42350ec56d50efbcea3b83276efe78c99f12eb44d43a37dac7389ee76",
  "ed40acf8079bc33c46de8e9e324d0df3c480954b597e321cc79e6652ee580170",
  "3f9e59d28dbfc518ff5db440479f1bda3ede524876bec136ba9ac0a36e12a4cd"),
 ("d07d2f8a600fbe90fe60ddee085c34b2e6314b09f37f54741c48c71b9fb0793e",
  "7f8b280c9a18da21b8f5832f72776e35a0960c3740a6fcac3f53ac1407bd079a",
  "ee266b324da6c52c00391c1f4c53ce39b4c00122d00f1d631377e528f497964d"))
WORDS=(60156,60132,60288)


def folder(h,i):
    d=h/"v2subtext29"/str(i)
    assert i in (1,2,3)and h.is_dir()and h.resolve()==h and d.resolve()==d
    assert not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def code():
    return dict(material=sha(Path(__file__)),cases=sha(Path(course.__file__)),parent=pin(x.code()))


@lru_cache(maxsize=3)
def origin(h,i):
    cfg=x.origin(h,i)
    checks=[pin([batch(i,k,a)for k in range(128)])for a in TRAIN]
    assert tuple(checks)==LOCK[i-1]
    return dict(**{key:cfg[key]for key in ("seed","package","actor","start","basis","engine")},
                parent=pin(cfg),code=code(),data=checks)


def lessons(a,i,z):
    assert a in TRAIN and 0<=z<8
    return [batch(i,k,a)for k in range(16*z,16*(z+1))]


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
        assert not x[:,:,39].count_nonzero()and x.shape[0]==16
        assert valid.sum(1).tolist()==[len(course.words(s))for s,label in pack]
    return data,r


@torch.no_grad()
def cache(h,i):
    d=folder(h,i)
    t=time.monotonic()
    guard(d,t,30*2**20)
    cfg=origin(h,i)
    actor,p=fixed(h,i,cfg)
    y={}
    for z in range(8):
        for a in TRAIN:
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
            print("SUBTEXT cache",i,a,z,row["pieces"],row["ms"],flush=True)
            guard(d,t)
    assert identity(actor)==cfg["actor"]
    meta=dict(cfg=cfg,parts={a:[y[a,z]for z in range(8)]for a in TRAIN})
    dest=d/"material.json"
    if not dest.exists():save(dest,meta)
    assert read(dest)==meta


def training(h,i,a):
    d=folder(h,i)
    cfg=origin(h,i)
    meta=read(d/"material.json")
    assert meta["cfg"]==cfg and a in TRAIN
    parts=[]
    for z in range(8):
        data,row=readpart(d,cfg,a,z)
        assert meta["parts"][a][z]==row
        parts.extend(data)
    assert len(parts)==128 and sum(int(valid.sum())for _,valid in parts)==WORDS[i-1]
    return parts,meta


if __name__=="__main__":
    setup()
    assert sys.argv[2]=="cache"
    for s in sys.argv[3:]:cache(Path(sys.argv[1]),int(s))
