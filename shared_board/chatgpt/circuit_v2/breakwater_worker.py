"""BREAKWATER. Convert a final *local-to-fit* restart to passive, flat numeric data.
The only payload returning from a worker is a vetted set of JSON scores plus floats.
Never import code or deserialise a Python object from a remote machine.
"""
from pathlib import Path
import os,sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import breakwater_fit as fit
from breakwater_run import path,w,k,torch,put,SAVES


def pack(inputs,home,seed,arm):
    d=path(home,seed,arm)
    book=w.read(d/"fit.json")
    ready=w.read(d/"pre.json")
    assert ready["curve"]==book["curve"][:5] and ready["tape"]==book["tape"]
    assert len(book["tape"])==10 and book["end"]==k.END
    proof=book["config"]
    assert proof==ready["config"] and proof["trainer"]==w.digest(Path(fit.__file__))
    assert proof["pilot"]==w.digest(d/"pilot.json")
    assert proof["protocol"]==w.read(d/"pilot.json")["config"]
    record=w.read(d/f"step{k.END}.json")
    assert record["spec"]==w.stamp(proof)
    data=fit.load(d/f"step{k.END}.pt",record["file"])
    assert all(record[q]==v for q,v in data["receipt"].items())
    assert data["rows"]==book["curve"] and data["tape"]==book["tape"]
    net=k.create(inputs/f"v2seafoldcourse{seed}",seed,arm,"cpu")
    assert w.flat(net)==proof["protocol"]["initial"]
    params=dict(net.named_parameters())
    assert set(data["model"])=={n for n,p in params.items()if p.requires_grad}
    with torch.no_grad():
        for n,v in data["model"].items():
            assert v.shape==params[n].shape and torch.isfinite(v).all()
            params[n].copy_(v)
    checks=("pilot.json","pre.json","fit.json")+tuple(f"step{j}.json"for j in SAVES)
    raw=d/"writer.f32"
    if not raw.exists():w.dump_flat(raw,net)
    whole=w.digest(raw)
    assert raw.stat().st_size==4*w.AMOUNT and whole==w.flat(net)==book["whole"]==record["full"]
    files={n:[(d/n).stat().st_size,w.digest(d/n)] for n in (*checks,"writer.f32")}
    info=dict(seed=seed,arm=arm,files=files,whole=whole,trainer=proof["trainer"])
    if not (d/"return.json").exists():put(d/"return.json",info)
    assert w.read(d/"return.json")==info
    print("BREAKWATER ready",seed,arm,whole,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    pack(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
