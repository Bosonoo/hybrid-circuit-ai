"""CROSSTIE. Matched decision margins on frozen OVERRULE. No changes to training."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import overrule_run as old
from overrule_run import (torch,base,read,save,fingerprint,sha,pin,setup,load,DECK,task,ARMS,
                            receive,mem,instruments)
from overrule_counts import rows
import shutil

ROOT="v2crosstie28"


def version():return dict(parent=pin(old.version()),run=sha(Path(__file__)))


def place(h,i):
    assert h.is_dir()and h==h.resolve()and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and not any((p/".git").exists()for p in d.parents)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def source(h,i):
    d=old.place(h,i)
    x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
    z=x["proof"]
    assert x["stamp"]==y["stamp"]==pin(z)and z==y["proof"]
    assert z["cfg"]["code"]==old.version()and z["cfg"]["deck"]==DECK
    for a in ARMS:
        r,=[t for t in rows("runs","overrule")if t["arm"]==a and t["seed"]==i]
        assert r["exam"]==x["stamp"]and r["repeat"]==sha(d/"repeat.json")
        assert z["cfg"]["models"][a]==r["model"]
    return z


def block(floor,s,parent,encoder,head,layers,ref,reverse):
    def order(q):return list(q)[::(-1 if reverse else 1)]
    name,d=ref["deck"],ref["depth"]
    b=task.block(name,d)
    cases=task.directions(name,d)
    assert len(b)==len(cases)==96
    cards=[q[0]for q in b]
    store=mem.allocate(floor,96,"register")
    prev=parent.initial(96)
    for lines in zip(*cards,strict=True):
        x=s.lines(lines)
        prev=parent(prev,x)[0]
        store=mem.write(floor,store,x,"register")
    assert fingerprint((store,prev))==ref["state"]
    model=store[0]
    data={}
    for k in order(range(4)):
        sample={}
        for slot in order(range(3)):
            obs,_,*_=receive(floor,model,encoder,head,s.lines([q[k][slot]for q in cases]))
            for a in order(ARMS):
                site=None
                for cut in order((0,1)):
                    v,m=layers[a](obs,cut=bool(cut))
                    assert v.shape==(96,4)and v.isfinite().all()
                    if site is None:site=m
                    else:assert torch.equal(site,m)
                    if not cut:
                        key=("positive","swapped","changed")[slot]
                        base=[q[key]for q in ref["data"][a]["negative"]if q["test"]==k]
                        assert v.argmax(1).tolist()==base
                    sample[slot,a,cut]=v.tolist()
        for a in ARMS:
            for cut in (0,1):
                data[k,a,cut]=list(zip(*(sample[s,a,cut]for s in (0,1,2)),strict=True))
    assert fingerprint((store,prev))==ref["state"]
    return dict(name=name,depth=d,state=ref["state"],
                log=[dict(arm=a,cut=cut,test=k,panel=[list(t)for t in v])
                     for (k,a,cut),v in sorted(data.items())])


@torch.no_grad()
def run(h,i,phase):
    t=time.monotonic()
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    d=place(h,i)
    d.mkdir(parents=True,exist_ok=True)
    guard(h,t)
    previous=source(h,i)
    cfg=previous["cfg"]
    tag=dict(seed=i,source=pin(previous),deck=DECK,code=version())
    path=d/(phase+".json")
    if path.exists():
        r=read(path);z=r["proof"]
        assert z["cfg"]==tag and pin(z)==r["stamp"]
        if rev:assert z==read(d/"exam.json")["proof"]
        return
    parent,s=base.load_base(h,i)
    floor,encoder,head,_=instruments(h,i,"rc",parent,s)
    layers={a:load(h,i,a)[0]for a in ARMS}
    def check():
        assert cfg["parent"]==fingerprint((head.state_dict(),floor.state_dict(),encoder.state_dict()))
        assert all(fingerprint(layer.state_dict())==cfg["models"][a]for a,layer in layers.items())
    check()
    groups=[u for u in previous["blocks"]if u["deck"]in task.NEW]
    assert len(groups)==4
    result={}
    for j in sorted(range(len(groups)),reverse=rev):
        result[j]=block(floor,s,parent,encoder,head,layers,groups[j],rev)
        guard(h,t)
    check()
    proof=dict(cfg=tag,answers=[result[j]for j in range(4)])
    if rev:assert proof==read(d/"exam.json")["proof"]
    save(path,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))
    guard(h,t)
    print("CROSSTIE",phase,i,pin(proof)[:14],round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    setup()
    for v in sys.argv[3:]:run(Path(sys.argv[1]),int(v),sys.argv[2])
