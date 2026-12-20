"""SATCHEL. Reuse the numerical control of satchel_recheck on the remaining arms."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from satchel_run import code, digest, store, fitted, prepared, arm_banks
from satchel_recheck import collect
from satchel_cases import KEYS, ARMSET, stamp


@torch.inference_mode()
def run(root,phase,arm,seed):
    assert arm in ARMSET[:-1] and phase in ("prior","after")
    choice=arm[:4]
    model=arm[4:]+str(seed)
    where=root/("v2satchel"+phase+arm+str(seed))
    where.mkdir(exist_ok=True)
    actor,port,proof=(fitted if phase=="prior" else prepared)(root,model,choice)
    cfg=dict(phase=phase,arm=arm,seed=seed,study=stamp(),code=code(),proof=proof,
             reset_repeat=digest(Path(__file__).with_name("satchel_recheck.py")),
             launcher=digest(Path(__file__)))
    path=where/"result.json"
    if path.exists():
        assert json.loads(path.read_bytes())["settings"]==cfg
        return
    t=time.monotonic()
    records={}
    for attr in KEYS:
        collect(actor,port.mask,arm,attr,records)
        print(phase,arm,seed,attr,len(records),round(time.monotonic()-t,2),flush=True)
    raw=json.dumps(records,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    p=where/"rows.private"
    if p.exists():
        assert p.read_bytes()==raw
    else:
        with p.open("xb") as f:
            f.write(raw)
    store(path,dict(settings=cfg,seconds=time.monotonic()-t,
                    private=sha256(raw).hexdigest(),conditions=len(records),banks=arm_banks(arm)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("phase",choices=("prior","after"))
    cli.add_argument("arm",choices=ARMSET)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    run(a.root,a.phase,a.arm,a.seed)
