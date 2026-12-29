"""CALLBOARD. Recompute each first contact independently on the actual saved history."""
from pathlib import Path
from functools import lru_cache
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import callboard_cell as cell
import cantilever_fit as fit
import stagebox_run as r
from stagebox_run import (load,lab,sim,torch,fingerprint,sha,pin,identity,PHASES,setup,save,
                          panel,v,earlier)
from callboard_cell import CUTS,READERS


def folder(h,i):
    d=h/"v2callboard29"/str(i)
    assert h.resolve()==h and h.is_dir()and i in (1,2,3)and d.resolve()==d
    assert not any((w/".git").exists()for w in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(d).free>17*2**30
    assert sum(x.stat().st_size for x in d.iterdir()if x.is_file())<512*2**20


def code():
    return dict(earlier=pin(lab.code()),stage=sha(Path(r.__file__)),fit=pin(fit.code()),
                cell=sha(Path(cell.__file__)),run=sha(Path(__file__)))


def file(d,c,j,rev):
    x=d/f"{c}_{j}_{int(rev)}.json"
    assert x.resolve()==x
    return x


def verified(h,i,c):
    d=r.folder(h,i)
    a,b=[lab.sealed(d/(phase+".json"))for phase,(s,_)in PHASES.items()if s==c]
    assert a==b
    cfg=a["proof"]["cfg"]
    assert cfg["source"]==pin(lab.code())and cfg["code"]==code()["stage"]
    assert cfg["lines"]==pin(panel(i))and cfg["seed"]==i and cfg["course"]==c
    return a


def models(h,i,c):
    record=verified(h,i,c)
    cfg=record["proof"]["cfg"]
    assert cfg["engine"]==str(torch.__version__)
    actor,doc=load(h,i,c,"joint")
    assert cfg["actor"]==identity(actor)and cfg["package"]==doc["sha"]
    p=v.basis()
    assert fingerprint(p)==cfg["basis"]
    heads={}
    weights={}
    for k in READERS:
        n,q=fit.load(h,i,k)
        heads[k]=n
        weights[k]=fingerprint(n.state_dict())
        assert q["cfg"]["seed"]==i and not n.training and sum(t.numel()for t in n.parameters())==7047
    return actor,heads,p,dict(seed=i,course=c,writer=cfg["actor"],package=doc["sha"],
            heads=weights,source=record["digest"],code=code(),engine=cfg["engine"],basis=cfg["basis"])


def compare(y,b):
    record=b["reply"]
    intact=y["results"]["joint"]
    assert (intact["attempt"],intact["emit"],intact["branch"])==(record["raw"][0],record["ids"][0],record["routes"][0])
    assert y["results"]["vocabulary"]["attempt"]==record["base"][0]
    assert y["memory"]==record["bank"]and y["order"]==record["order"]
    assert y["a"]==round(1.e6*record["quiet"])and y["b"]==round(1.e6*record["route"])
    assert y["volts"]==b["volts"]and y["input"]==b["signals"]


def branches(h,i,c,j,ref):
    d=r.folder(h,i)
    a,b=[lab.sealed(r.file(d,c,j,rev))for rev in (False,True)]
    assert a["proof"]==b["proof"]and a["digest"]==ref["parts"][j]
    assert a["proof"]["j"]==j and a["proof"]["cfg"]==pin(ref["cfg"])
    return a["proof"]


def session(h,i,c,j,rev,ref,actor,heads,p,blank,check):
    x=branches(h,i,c,j,ref)
    base=lab.verified(r.folder(h,i)/f"{c}_state{j}.pt",x["mark"],2**20)
    assert fingerprint(base)==x["start"]
    results={}
    for k in v.order((0,5,10,11)if check else range(12),rev):
        f,n=divmod(k,4)
        line=panel(i)[f][j][n]
        reference=x["branches"][k]
        assert pin(line)==reference["reply"]["query"]and reference["reply"]["before"]==x["start"]
        result=cell.first(actor.author,heads,p,line,earlier.frozen(base),blank(f,n,j))
        compare(result,reference)
        assert fingerprint(base)==x["start"]
        results[k]=result
    return dict(j=j,start=x["start"],source=pin(x),items=[results[k]for k in sorted(results)])


@torch.no_grad()
def run(h,i,phase):
    c,rev=("opening",False)if phase=="check"else PHASES[phase]
    t=time.monotonic()
    d=folder(h,i)
    guard(d,t)
    actor,heads,p,cfg=models(h,i,c)
    ref=verified(h,i,c)["proof"]
    check=phase=="check"
    @lru_cache(maxsize=12)
    def batch(f,n):
        block,_,_=v.extract(actor.author,p,[q[n]for q in panel(i)[f]])
        exam=lab.sealed(r.folder(h,i)/f"{c}_blank_{f}_0.json")["proof"]
        assert exam["cfg"]==pin(ref["cfg"])and exam["entries"][str(n)]["signals"]==fingerprint(block)
        return v.observed(block,"middle")
    def neutral(f,n,j):
        x,_,valid=batch(f,n)
        w=int(valid[j].sum())
        return x[j:j+1,:w],None,valid[j:j+1,:w]
    parts={}
    with sim.model.routed(actor.author.net,"slow"):
        if check:
            y=session(h,i,c,0,False,ref,actor,heads,p,neutral,True)
            assert y==session(h,i,c,0,True,ref,actor,heads,p,neutral,True)
            assert identity(actor)==cfg["writer"]
            print("CALLBOARD",i,"saved first contacts agree",pin(y))
            return
        for block in v.order(range(4),rev):
            t=time.monotonic()
            spent=0
            for j in v.order(range(6*block,6*block+6),rev):
                guard(d,t)
                dest=file(d,c,j,rev)
                if not dest.exists():
                    start=time.monotonic()
                    result=session(h,i,c,j,rev,ref,actor,heads,p,neutral,False)
                    q=dict(cfg=pin(cfg),result=result)
                    if rev:assert q==lab.sealed(file(d,c,j,False))["proof"]
                    save(dest,dict(proof=q,digest=pin(q),ms=round((time.monotonic()-start)*1000)))
                x=lab.sealed(dest)
                assert x["proof"]["cfg"]==pin(cfg)and x["proof"]["result"]["j"]==j
                if rev:assert x["proof"]==lab.sealed(file(d,c,j,False))["proof"]
                parts[j]=x["digest"]
                spent+=x["ms"]
                guard(d,t)
                assert spent<3600000
                if j%4==0:print("CALLBOARD",i,phase,j,spent,flush=True)
    assert identity(actor)==cfg["writer"]
    for k,n in heads.items():assert fingerprint(n.state_dict())==cfg["heads"][k]
    proof=dict(cfg=cfg,parts=[parts[j]for j in range(24)])
    dest=d/(phase+".json")
    if not dest.exists():save(dest,dict(proof=proof,digest=pin(proof)))
    assert lab.sealed(dest)["proof"]==proof
    if rev:assert lab.sealed(d/(c+".json"))["proof"]==proof


if __name__=="__main__":
    setup()
    for s in sys.argv[3:]:run(Path(sys.argv[1]),int(s),sys.argv[2])
