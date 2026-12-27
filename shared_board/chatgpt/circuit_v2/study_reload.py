"""Load a private local step 100 from the exact bytes that were hashed.

The usual sequential writer, flush, full readback and independent restart
remain. Only one sequential read is needed in the restoring process. No
second pass over disk by the zip reader. Never use on a worker return.
Example (run pre and fit separately)
    python -I -B study_reload.py INPUTS TRIALS briar fit 1/short
"""
from pathlib import Path
import sys,io,time,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_volumes as vol
import study_writes as streaming
import worldschool_train as t
from worldschool_train import torch,proof,w

LIMIT=710*2**20


def verified(p,stamp):
    assert p==p.resolve() and p.is_file() and p.name=="step100.pt"
    before=p.stat()
    assert 0<before.st_size<LIMIT
    buf=io.BytesIO()
    with p.open("rb")as source:
        while block:=source.read(4<<20):
            assert buf.write(block)==len(block) and buf.tell()<LIMIT
    assert p.stat().st_mtime_ns==before.st_mtime_ns and buf.tell()==p.stat().st_size==before.st_size
    if hashlib.sha256(buf.getbuffer()).hexdigest()!=stamp:raise ValueError("restart digest changed")
    buf.seek(0)
    return buf


def restore(root,j,spec,part,opt):
    assert j==100 and spec["seed"] in (1,2,3)
    begin=time.monotonic()
    r=w.read(root/f"step{j}.json")
    p=root/f"step{j}.pt"
    assert r["spec"]==w.stamp(spec)
    with verified(p,r["file"])as buf:
        v=torch.load(buf,map_location="cpu",weights_only=True)
    assert v["group"]==spec and v["at"]==r["at"]==j
    part.load_state_dict(v["layer"],strict=True)
    assert w.flat(part)==r["params"]
    opt.load_state_dict(v["optimizer"])
    tail=tuple(tuple(x.cuda()for x in group)for group in v["state"])
    assert proof(part,opt,tail)==r["proof"]
    hist=v["history"]
    assert w.stamp(hist)==r["history"] and len(hist)==j
    torch.set_rng_state(v["cpu"])
    torch.cuda.set_rng_state(v["gpu"])
    print("verified reload",j,r["file"],round(time.monotonic()-begin,2),flush=True)
    return tail,hist,v["durations"]


def run(h,out,group,phase,tag):
    assert phase in ("pre","fit") and group in ("briar","calicor","tinker")
    i,arm=tag.split("/")
    i=int(i)
    home=vol.split(h,out)
    assert i in (1,2,3) and h==h.resolve() and out==out.resolve() and out!=h
    if group=="calicor":import calicor_train as a
    elif group=="tinker":import tinker_train as a
    else:import briar_train as a
    assert a.t is t
    t.restore=restore
    streaming.install(t,out)
    print("loader",group,phase,tag,w.digest(Path(__file__)),flush=True)
    if group=="calicor":a.learn(home,i,arm,phase)
    else:a.fit(h,out,i,arm,phase)


def test():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory()as q:
        p=Path(q).resolve()/"step100.pt"
        x=torch.arange(1300000,dtype=torch.float32)
        with p.open("xb")as raw:torch.save(dict(test=x,tail=x[-1:]),raw)
        mark=w.digest(p)
        with verified(p,mark)as f:
            loaded=torch.load(f,map_location="cpu",weights_only=True)
        assert torch.equal(loaded["test"],x)
        assert loaded["tail"].untyped_storage().data_ptr()==loaded["test"].untyped_storage().data_ptr()
        with p.open("ab")as g:g.write(b"change")
        try:verified(p,mark)
        except ValueError:pass
        else:raise AssertionError("bad hash")
    print("step 100 load checked for full length, shared tensors and corruption")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:test()
    else:run(*map(Path,sys.argv[1:3]),*sys.argv[3:])
