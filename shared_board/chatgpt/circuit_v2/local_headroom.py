"""Local scheduling for older deterministic studies after a low-space refusal.

Wait for real free space before calling existing checks. Never invent free bytes.
For an interrupted STAGECRAFT exam, recompute already written rows and require
identical canonical bytes. Leave the files in place. No resume from a timed score.
"""
import json
import os
from pathlib import Path
from shutil import disk_usage
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
MIN=14*2**30


def wait_disk(p,timeout=900):
    until=time.monotonic()+timeout
    observed=disk_usage(p)
    if observed.free>MIN:return observed
    print("waiting for local headroom",flush=True)
    while observed.free<=MIN:
        if time.monotonic()>=until: raise RuntimeError("return later")
        time.sleep(8)
        observed=disk_usage(p)
    print("headroom restored",flush=True)
    return observed


def repeat(folder,p,data,write):
    assert p.parent==folder and p.resolve()==p
    wait_disk(folder)
    if not p.exists():return write(p,data)
    from hashlib import sha256
    allowed=[f"{name}_{j}_{k}.json"for name in ("common","novel","retained")
             for j in range(4 if name!="retained"else 1)for k in (0,1)]
    if p.name not in allowed:raise FileExistsError("only repeat numerical panels")
    raw=json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    if p.read_bytes()!=raw:raise ValueError("existing result differs")
    print("matching previous panel",p.name,flush=True)
    return sha256(raw).hexdigest()


def run(h,case,a,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and i in (1,2,3)
    assert a in ("barebriefbase","bareequalres","onceballadlarge")
    assert disk_usage(h).free>15*2**30
    if case=="bridgework":
        import bridgework_run as job
        assert phase in ("fit","replay")
        job.disk_usage=wait_disk
    elif case=="stagecraft":
        import stagecraft_read as job
        assert phase in ("exam","replay")
        job.b.disk_usage=wait_disk
        if phase=="exam":
            folder=job.b.folder(h,a,i)
            original=job.write
            assert not (folder/"exam.json").exists()
            job.write=lambda p,m:repeat(folder,p,m,original)
    elif case=="stagefit":
        import stagecraft_fit as job
        assert phase in ("pre","fit")
        job.disk_usage=wait_disk
    elif case=="casting":
        import casting_visit as job
        job.disk_usage=wait_disk
    else:raise ValueError("unknown study")
    job.run(h,a,i,phase)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3],int(sys.argv[4]),sys.argv[5])
