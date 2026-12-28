"""TOWNHALL. Private replay to public proof without pieces, text or state."""
from pathlib import Path
import sys,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import townhall_counts as counts
from townhall_counts import pin
from report import output


def sha(path):
    assert path.resolve()==path
    with path.open("rb")as f:
        d=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b""):d.update(block)
        return d.hexdigest()


def report(h):
    a=[];b=[]
    for i in (1,2,3):
        d=h/"v2townhall28"/str(i)
        assert d.resolve()==d
        names=("ref","replay","check")
        if not all((d/f"{k}.json").is_file()for k in names):continue
        def record(k):
            path=d/f"{k}.json"
            assert path.resolve()==path
            return json.loads(path.read_bytes())
        z=record("sealed")
        assert sha(d/"writer.pt")==z["sha"]and z["bytes"]==(d/"writer.pt").stat().st_size
        assert z["cfg"]["seed"]==i
        x,y,g=[record(k)for k in names]
        for t in (x,y,g):
            assert pin(t["proof"])==t["stamp"]
            cfg=t["proof"]["cfg"]
            assert cfg["runner"]==sha(Path(__file__).with_name("townhall_run.py"))
            assert cfg["package"]==z["sha"]and cfg["model"]==z["cfg"]["model"]
            assert cfg["seed"]==i and cfg["n"]==(12 if t is g else 1)
        assert x["proof"]==y["proof"]
        p=x["proof"]
        r=g["proof"]
        assert p["before"]==record("boundary")and sha(d/"state.pt")==p["before"]["sha"]
        assert r["temperature"]<95 and r["allocation"]<=int(6.5*2**30)
        probes=[]
        for one,twelve in zip(p["data"],r["probes"],strict=True):
            assert all(one[k]==twelve[k]for k in ("j","panel"))
            for part in ("response","post"):
                entry=dict(seed=i,j=one["j"],panel=one["panel"],part=part,first=one["state"],final=one["final"])
                for tag,item in (("cpu",one),("gpu",twelve)):
                    entry.update({tag+"_"+k:v for k,v in item[part].items()})
                probes.append(entry)
        a.append(dict(seed=i,model=cfg["model"],source=z["cfg"]["source"],pack=z["sha"],params=z["cfg"]["params"],
                 file_bytes=z["bytes"],state_bytes=p["before"]["bytes"],values=cfg["live"],steps=p["before"]["ticks"],
                 boundary=p["before"]["sha"],initial=x["stamp"],replay=y["stamp"],gpu=r["n"],matching=r["measured"],
                 exam=g["stamp"],items=pin(probes),code=pin(z["cfg"]["code"]),
                 cpu_ms=round(x["seconds"]*1000),again_ms=round(y["seconds"]*1000),gpu_ms=round(g["seconds"]*1000)))
        b.extend(probes)
    for k,v in dict(items=b,runs=a,summary=counts.check(a,b)).items():output(f"townhall_{k}_001.csv",v)
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
