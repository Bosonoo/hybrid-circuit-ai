"""LECTERN. Isolated full-precision exam observations. No model training in this process."""
from pathlib import Path
import sys,time,shutil,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import vocative_run as v
from vocative_run import setup,read,save,torch,pin,src,identity,basis,sha,extract,fingerprint


def folder(h,i):
    d=h/"v2lecternsignals29"/str(i)
    assert i in (1,2,3)and h.is_dir()and h.resolve()==h and d.resolve()==d
    assert not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def room(d,t,reserve=0):
    assert time.monotonic()-t<3600
    assert shutil.disk_usage(d).free>17*2**30+reserve
    assert sum(p.stat().st_size for p in d.iterdir()if p.is_file())+reserve<2**31


def parent(h,i):
    a,b,signals=v.validated(h,i,v.project(h,i))
    assert a["stamp"]==b["stamp"]
    assert len(signals)==len(v.panelnames())==144
    return dict(seed=i,code=sha(Path(__file__)),parent=pin(a["cfg"]),exam=a["stamp"]),[s[0]for s in signals]


def checked(d,index,cfg,expected):
    path=d/f"f{index}.pt"
    assert path.resolve()==path
    record=d/f"f{index}.json"
    assert record.resolve()==record
    row=read(record)
    assert row["config"]==pin(cfg)and row["i"]==index and row["lines"]==expected["lines"]
    assert row["file"]==sha(path)and path.stat().st_size==row["bytes"]<2**24
    samples=torch.load(path,map_location="cpu",weights_only=True)
    assert len(samples)==4 and [fingerprint(z)for z in samples]==expected["signals"]==row["signals"]
    assert all(len(q)==3 and q[2].size(0)==24 and q[2].dtype==torch.bool for q in samples)
    return samples,row


@torch.no_grad()
def cache(h,i):
    d=folder(h,i)
    cfg,ref=parent(h,i)
    actor,build=src.load(h,i,"joint")
    probe=read(v.folder(h,i)/"check.json")["cfg"]
    project=basis()
    assert probe["package"]==build["sha"]and probe["project"]==fingerprint(project)
    assert identity(actor)==probe["author"]
    t=time.monotonic()
    clocks={}
    output=[]
    for idx,(key,r)in enumerate(zip(v.panelnames(),ref,strict=True)):
        family=key[1]if key[-1]<0 else key[0]
        start=clocks.setdefault(family,time.monotonic())
        path=d/f"f{idx}.pt"
        meta=d/f"f{idx}.json"
        assert path.resolve()==path and meta.resolve()==meta
        room(d,start,2**24)
        if not meta.exists():
            begin=time.monotonic()
            if not path.exists():
                lines=v.questions(key)
                assert pin(lines)==r["lines"]
                batches=[]
                steps=work=0
                for j in range(4):
                    x,n,m=extract(actor.author,project,[q[j]for q in lines])
                    assert fingerprint(x)==r["signals"][j]
                    batches.append(x)
                    steps+=n
                    work+=m
                assert steps==r["n"]and work==r["padded"]
                tmp=d/f"f{idx}.{os.getpid()}.{time.time_ns()}.part"
                with tmp.open("xb")as f:
                    torch.save(batches,f)
                    f.flush()
                    os.fsync(f.fileno())
                assert tmp.stat().st_size<2**24
                tmp.rename(path)
            assert path.stat().st_size<2**24
            assert [fingerprint(z)for z in torch.load(path,map_location="cpu",weights_only=True)]==r["signals"]
            save(meta,dict(i=idx,config=pin(cfg),lines=r["lines"],signals=r["signals"],
                      file=sha(path),bytes=path.stat().st_size,ms=round(1000*(time.monotonic()-begin))))
        _,entry=checked(d,idx,cfg,r)
        output.append(entry)
        room(d,start)
        if idx%6==5 or idx==0:
            print("LECTERN",i,idx+1,family,round(time.monotonic()-t,1),flush=True)
    assert identity(actor)==probe["author"]
    report=dict(cfg=cfg,files=pin(output),n=len(output),bytes=sum(q["bytes"]for q in output),
                ms=sum(q["ms"]for q in output))
    final=d/"check.json"
    if not final.exists():save(final,report)
    assert report==read(final)
    print("LECTERN cache",i,report["n"],report["bytes"],report["ms"],flush=True)


if __name__=="__main__":
    setup()
    for k in sys.argv[2:]:cache(Path(sys.argv[1]),int(k))
