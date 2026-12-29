"""Version-pinned school training driver for a CPU-built PROSCENIUM parent on a local GPU.

Keep original pack and CPU evaluation contracts intact. Check both authors' source,
hashes, engine pair, intake, numerical identity, initial free calibration and held
future test. Only start the trainer after the CPU computation in this build agrees.
"""
from pathlib import Path
from unittest.mock import patch
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import openhouse_train as dialogue
import worksheet_train as mixed
from openhouse_train import hear,sha,pin,verify,torch,identity,save,setup

import proscenium_pack as lab
assert hear.lab.load is lab.load
CPU="2.14.1+cpu"
GPU="2.14.1+cu130"


def transport(h,i):
    assert str(torch.__version__)==GPU
    prior=lab.link
    d=prior.folder(h,i)
    base=prior.read(d/"sealed.json")
    assert base["cfg"]["seed"]==i and base["cfg"]["code"]==prior.code()
    assert base["cfg"]["deck"]==prior.cases.seal(i)==prior.DECK
    assert (d/"desk.pt").stat().st_size==base["size"] and sha(d/"desk.pt")==base["sha"]
    p=lab.folder(h,i)
    rec=lab.read(p/"sealed.json")
    cfg=rec["cfg"]
    assert cfg["seed"]==i and cfg["code"]==lab.code()and cfg["n"]==lab.TOTAL and cfg["steps"]==2560
    assert cfg["deck"]==lab.DECK==lab.cases.audit(i)and (p/"desk.pt").stat().st_size==rec["size"]
    assert cfg["parent"]==base["sha"] and cfg["engine"]==base["cfg"]["engine"]==CPU
    assert sha(p/"desk.pt")==rec["sha"]
    return rec


def run(h,i,phase,course):
    assert sys.flags.isolated and not sys.flags.optimize
    assert phase in ("pre","fit")and course in ("dialogue",*mixed.teach.ARMS)
    t0=time.monotonic()
    new=course!="dialogue"
    fit,args=(mixed,(course,))if new else(dialogue,())
    d=fit.workspace(h,i,*args)
    home=fit.folder(h,i)
    fit.budget(d,t0,0,True)
    cache=verify(home/"cache.json")
    original=verify(d/"check.json")
    assert cache["engine"]==CPU and cache["cfg"]==original["cfg"]["source"]
    assert sha(home/"cache.json")==original["cfg"]["checkpoint"]
    # Both pack hash checks include source and file provenance. Loading, state
    # reconstruction and all additional validation use the original code.
    with patch.object(lab,"proof",transport):
        def agreement():
            actor,src=fit.get_parent(h,i)
            assert src==cache["cfg"] and identity(actor)==src["parent"]
            net=actor.author.net
            assert fit.config(d,net,fit.teach.trainable(net),src)==original["cfg"]
            sample=next(fit.batches(home,src))
            parity=fit.calibration(h,i,d,actor,src,sample)
            assert original["parity"]==parity,[k for k in parity if parity[k]!=original["parity"][k]]
            return dict(input=CPU,engine=GPU,source=sha(Path(__file__)),proof=pin(original),
                        initial=identity(actor),pack=src["pack"],parity=parity)
        row=agreement()
        witness=d/"device.json"
        if not witness.exists():
            assert phase=="pre"
            save(witness,dict(proof=row,digest=pin(row),seconds=time.monotonic()-t0))
        assert verify(witness)==row
        print("SCHOOL",i,phase,course,"identical calibration",row["initial"],flush=True)
        fit.train(h,i,phase,*args)
        assert time.monotonic()-t0<3600


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
