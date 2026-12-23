"""Read only validated decision traces. No visual, model or private text transfer."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carrytone_run as run
import carrytone_pairs as paired
from carrytone_run import w,KINDS,ARMS
from carrytone_totals import compute
import report
H=report.DATA


def study(t,i):
    p=Path(f"v2carrytone{i}")
    paired_root=Path(f"v2carrytonepairs{i}")
    if not (H/paired_root/"replay.json").exists():return
    one=report.read(paired_root/"exam.json")
    two=report.read(paired_root/"replay.json")
    verified=one["proof"]
    assert verified==two["proof"]and verified["seed"]==i
    assert verified["scorer"]==w.digest(Path(paired.__file__))
    assert len(verified["sets"])==3 and verified["source"]==w.digest(H/p/"replay.json")
    x=report.read(p/"exam.json")
    y=report.read(p/"replay.json")
    cert=x["proof"]
    assert cert==y["proof"]and cert["seed"]==i and cert["files"]==run.scripts()
    root=Path(f"v2damper{i}")
    prev=report.read(root/"replay.json")["proof"]
    assert prev["files"]==run.methods()
    assert cert["parent"]==w.digest(H/root/"replay.json")and cert["params"]==137507
    images=report.read(p/"frames.json")
    assert w.digest(H/p/"frames.json")==cert["deck"]and w.stamp(images)==cert["cases"]
    assert len(images)==304 and len(cert["sets"])==9
    matches=paired.twins(images)
    assert verified["twins"]==w.stamp(matches)
    for z,c in zip(images,run.cases.check(),strict=True):
        assert tuple(z[k]for k in ("style","j","n","span","y","glyphs"))==(*c[:-1],len(c[-1]))
        t["images"].append(dict(seed=i,**z))
    t["study"].append(dict(seed=i,parameters=cert["params"],previous=cert["parent"],inputs=cert["input"],
        deck=cert["deck"],files=w.stamp(cert["files"]),seconds=x["seconds"],repeat=y["seconds"],
        keyed=verified["twins"],scorer=verified["scorer"],elapsed=one["seconds"],again=two["seconds"],
        paired=w.digest(H/paired_root/"exam.json"),check=w.digest(H/paired_root/"replay.json"),
        exam=w.digest(H/p/"exam.json"),replay=w.digest(H/p/"replay.json")))
    for k in KINDS:
        for a in ARMS:
            tag=k+"_"+a
            prior=root/(tag+".json")
            current=p/(tag+".json")
            net=report.read(prior)["training"]["trained"]
            assert prev["runs"][tag]==w.digest(H/prior)
            r=report.read(current)
            assert r["weights"]==net and cert["sets"][tag]==w.digest(H/current)
            if a!="start":assert w.digest(H/root/(tag+".f32"))==net
            identity=dict(seed=i,kind=k,arm=a)
            assert 0<=r["serial"]<run.LIMIT and 0<=r["check"]<run.LIMIT
            t["proofs"].append(dict(**identity,trained=net,prior=prev["runs"][tag],
                record=cert["sets"][tag],serial=r["serial"],check=r["check"]))
            for z,v,m in zip(images,r["outputs"],r["stop"],strict=True):
                t["votes"].append(dict(**identity,
                       **{b:z[b]for b in ("style","j","n","span","y","row","exact","overlap")},
                       silent=v[0],answer=v[1],story=v[2],stop=m))
            t["prefix"].extend(dict(**identity,**v)for v in r["trace"])
            if k=="rc":
                t["adjacent"].extend(dict(**identity,**v)for v in r["pair"])
                f=paired_root/(tag+".json")
                corrected=report.read(f)
                assert w.digest(H/f)==verified["sets"][tag]and corrected["weights"]==net
                assert corrected["source"]==cert["sets"][tag]and 0<=corrected["check"]<run.LIMIT
                assert matches==[(z["first"],z["second"])for z in corrected["signals"]]
                t["checks"].append(dict(**identity,record=verified["sets"][tag],gap=corrected["check"]))
                t["signals"].extend(dict(**identity,**v)for v in corrected["signals"])
            else:assert not r["pair"]
    compute(t,i)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for label,rows in t.items():
        for k in range(0,len(rows),700):
            report.output(f"carrytone_{label}_{k//700+1:02d}.csv",rows[k:k+700])
    print("CARRYTONE",{k:len(v)for k,v in t.items()})


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()
