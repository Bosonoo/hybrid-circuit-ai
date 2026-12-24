"""FLYKEEP. Only anonymous answer indices, measurements and digests leave the lab."""
from collections import defaultdict
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flykeep_exam as lab
from rattan_scores import read,digest,ROOT,HERE,report
from test_flykeep_public import compute

r=lab.r
c,d=r.c,r.d


def fits(t,site,i,k,a,ck,initial):
    if not (site/"repeat.json").is_file():return
    start,again=[read(site/(q+".json"))for q in ("fit","repeat")]
    p=start["proof"]
    assert p==again["proof"]and p["code"]==r.code()
    assert p["check"]==ck and p["initial"]==initial["begin"]
    assert p["trace"]==lab.seal(json.dumps(start["trace"],sort_keys=True).encode())
    assert p["weights"]==digest(site/"final.pt")and p["cut"]==digest(site/"cut.pt")
    assert (i,k,a)==(p["seed"],p["reader"],p["arm"])
    assert p["n"]==initial["n"]and p["width"]==initial["dim"] and p["steps"]==r.N
    base_path=lab.prior.root(ROOT,i,k,"product")
    old=read(base_path/"fit.json")
    assert old["proof"]==read(base_path/"repeat.json")["proof"]
    assert old["proof"]["code"]==lab.prior.r.code()
    compare=("stream","observation","step","ticks","active","events","asks")
    assert all(all(a[n]==b[n]for n in compare)for a,b in zip(start["trace"],old["trace"],strict=True))
    key=dict(seed=i,reader=k,arm=a)
    for v in start["trace"]:t["steps"].append(dict(**key,**v))
    t["fits"].append(dict(**key,model=p["last"],parent=old["proof"]["trace"],coefficients=p["weights"],check=p["check"],
                 cut=p["cut"],trace=p["trace"],fit=digest(site/"fit.json"),repeat=digest(site/"repeat.json"),
                 time=start["seconds"],again=again["seconds"],recovered=again["verified"]))


def played(t,i,k,a,meta,ck):
    site=lab.root(ROOT,i,k,a)
    if not (site/"replay.json").is_file():return
    first,last=[read(site/(s+".json"))for s in ("exam","replay")]
    p=first["proof"]
    assert p==last["proof"]and p["code"]==lab.sources()
    assert (p["seed"],p["reader"],p["arm"],p["prior"])==(i,k,a,ck)
    key=dict(seed=i,reader=k,arm=a)
    assert set(p["parents"])==({"slots"}if k=="rc"else set(r.HOLD))
    if a=="before":
        path=lab.prior.root(ROOT,i,k,"product")
        back=read(path/"replay.json")["proof"]
        assert back["code"]==lab.prior.sources()and back["net"]==p["net"]
        assert back["parents"]==p["parents"]and p["fit"]==digest(path/"repeat.json")
        assert all(p["panels"][m]==v for m,v in back["panels"].items())
    for holder,q in p["parents"].items():
        assert q["source"]==meta["parents"][holder]
        assert q["width"]==30 and q["n"]==(213 if holder=="slots"else 219)
        origin=r.vault.parent.site(ROOT,i,holder,"store_pair")
        assert q["source"]==digest(origin/"repeat.json")
        assert read(origin/"repeat.json")["proof"]["last"]==q["net"]
        if k!="ideal":
            item=p["resume"][holder]
            assert item["file"]==digest(site/(holder+".npy"))
        else:item=dict(file="none",cut=0,starting="none",suffix="none")
        t["holders"].append(dict(**key,holder=holder,**q,**item))
        for panel in d.PANELS:
            rows=p["panels"][holder+"_"+panel]
            for j,entry in enumerate(rows):
                assert entry["levels"]==p["panels"]["slots_"+panel][j]["levels"]
                t["groups"].append(dict(**key,holder=holder,panel=panel,j=j,**entry))
    t["runs"].append(dict(**key,net=p["net"],width=p["width"]+62,reader_n=p["params"],fit=p["fit"],
              entry=p["prior"],exam=digest(site/"exam.json"),replay=digest(site/"replay.json"),
              script=p["code"]["exam"],seconds=first["seconds"],again=last["seconds"]))


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        ck=r.place(ROOT,i)/"check.json"
        if not ck.is_file():continue
        info=read(ck)
        p=info["proof"]
        assert p["code"]==r.code()and p["seed"]==i
        assert len(p["proofs"])==6
        surface=digest(ck)
        for q in p["proofs"]:
            k,a=q["reader"],q["arm"]
            assert set(q["checks"])==set(r.HOLD)
            largest=max(max(z["err"],z["gap"])for z in q["checks"].values())
            t["checks"].append(dict(seed=i,reader=k,arm=a,begin=q["begin"],after=q["net"],n=q["n"],
                    width=q["dim"],receipt=surface,initial=p["stream"],deck=lab.seal(
                    json.dumps(p["schedule"],sort_keys=True).encode()),largest=largest,time=info["seconds"],
                    loss=q["loss"],early=q["early"],late=q["late"],gate=q["gate"]))
            for v,item in q["checks"].items():
                t["cold"].append(dict(seed=i,reader=k,arm=a,holder=v,parent=p["parents"][v],**item))
            fits(t,r.site(ROOT,i,k,a),i,k,a,surface,q)
            played(t,i,k,a,p,surface)
        for k in c.KINDS:played(t,i,k,"before",p,surface)
    compute(t)
    return t


def emit():
    t=collect()
    for k,data in t.items():
        for j in range(0,len(data),720):
            report.output("flykeep_%s_%03d.csv"%(k,1+j//720),data[j:j+720])
    print("FLYKEEP",len(t["checks"]),len(t["fits"]),len(t["runs"]),len(t["groups"]),t["contrast"])


if __name__=="__main__":emit()
