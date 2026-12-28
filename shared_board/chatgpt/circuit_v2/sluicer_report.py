"""SLUICE. Match proof and frozen legacy contacts before anonymised release."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sluicer_counts import total,MODES,PANELS,pin,verify
from report import output


def read(p):
    assert p.resolve()==p and p.is_file()
    return json.loads(p.read_bytes())


def sha(p):
    assert p.resolve()==p and p.is_file()
    return hashlib.sha256(p.read_bytes()).hexdigest()


def report(h):
    runs=[];items=[]
    root=Path(__file__).resolve().parent
    for i in (1,2,3):
        d=h/"v2sluicer28"/str(i)
        if not (d/"repeat.json").is_file():continue
        x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
        z=x["proof"];cfg=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]and cfg["i"]==i
        for k,s in (("cell","cell"),("run","run")):
            assert cfg["code"][k]==sha(root/f"sluicer_{s}.py")
        base=read(h/"v2sluice28"/str(i)/"exam.json")
        assert cfg["code"]["previous"]==pin(base["proof"]["cfg"]["code"])
        assert cfg["prior"]==pin(base["proof"])==base["stamp"]
        assert all(z[k]==base["proof"][k]for k in ("earlier","challenge"))
        data=[]
        jobs=[(m,p,j)for m in MODES for p in PANELS for j in range(48,96,12)]
        for (m,p,j),u in zip(jobs,z["cases"],strict=True):
            assert len(u["examples"])==12
            for k,v in enumerate(u["examples"],j):
                data.append(dict(seed=i,mode=m,panel=p,j=k,before=u["before"],anchor=u["anchor"],
                                after=u["after"],receipt=pin(u),**v))
        items.extend(data)
        runs.append(dict(seed=i,prior=cfg["prior"],model=cfg["model"],code=pin(cfg["code"]),deck=cfg["deck"],
            items=pin(data),early=sum(int(v["use"]or v["hold"])for v in z["earlier"]),
            withdrawn=sum(1-v["rejected"]for v in z["challenge"]),exam=x["stamp"],repeat=sha(d/"repeat.json"),
            exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
    for k,v in dict(runs=runs,items=items,**total(runs,items)).items():
        for t in range(0,len(v),480):output(f"sluicer_{k}_{t//480+1:03d}.csv",v[t:t+480])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
