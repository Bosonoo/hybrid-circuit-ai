"""Check CROSSTOWNR against the original immutable training histories."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosstown_pack as p


def directory(trial,i,a):
    assert i in (1,2,3) and a in ("open","fresh")
    return trial/f"v2crosstownr{i}"/a


def origin(trial,i,a):
    root=trial/f"v2crosstown{i}"
    candidates=[d for d in [root/a,*root.glob(f"leased_{a}_*")]if (d/"return.json").is_file()]
    assert len(candidates)==1
    return candidates[0]


def load(trial,i,a,weights=False):
    d=directory(trial,i,a)
    ref=origin(trial,i,a)
    header=p.header((ref/"return.json").read_bytes(),i,a)
    for name in ("fit.json","step24000.json","step32000.json"):
        assert header["files"][name][1]==p.sf.digest(ref/name)
    fit=p.safeobj((ref/"fit.json").read_bytes())
    check=p.safeobj((d/"ending.json").read_bytes(),2000000)
    assert check["source"]==header["files"]["fit.json"][1]
    assert check["seed"]==i and check["arm"]==a
    assert check["version"]==p.sf.digest(Path(__file__).with_name("crosstownr_worker.py"))
    assert check["initial"]==p.safeobj((ref/"step24000.json").read_bytes())["full"]
    assert check["unchanged"]==fit["whole"]==header["whole"]==p.safeobj((ref/"step32000.json").read_bytes())["full"]
    assert check["initial"]!=check["whole"]!=check["unchanged"]
    assert len(fit["tape"])==10 and check["tape"]==p.stamp(fit["tape"])
    assert check["steps"]==8000 and check["matches"]==320 and check["alpha"]==1.-2.**(-1./8.)
    assert check["actual"]==p.stamp(fit["curve"])
    assert len(check["averaged"])==320
    curve=fit["curve"][:961]+check["averaged"]
    assert check["curve"]==p.stamp(curve)
    assert [q["step"]for q in curve]==list(range(0,32001,25))
    for q,r in zip(curve,fit["curve"],strict=True):
        assert set(q)==set(r)
        assert q["floor"]==r["floor"] and q["risk"]==r["risk"] and q["peak"]==r["peak"]
        assert 0<=q["practice"]<=300 and 0<=q["monitor"]<=115
        assert len(q["practice_top"])==300 and len(q["monitor_top"])==115
    data=None
    if weights:
        import numpy as np
        path=d/"writer.f32"
        assert path.resolve()==path.absolute() and path.stat().st_size==4*p.COUNT
        data=bytearray(4*p.COUNT)
        with path.open("rb")as f:
            assert f.readinto(data)==len(data) and not f.read(1)
        assert hashlib.sha256(data).hexdigest()==check["whole"]
        x=np.frombuffer(data,dtype="<f4")
        assert np.isfinite(x).all()and np.abs(x).max()<10000
    return check,curve,data
