"""Change only the duration of the location hold in the FERRY optical cell."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import ferry_cell
from ferry_run import (BODIES,SCENES,PRIMARY,place as previous,directory,setup,restore,
                       runner,panel_test,plan,digest,signature,store,HOLD)

DURATION=24


def place(root,f,i):
    return root/("v2ferryr"+f+str(i))


@contextmanager
def longer():
    # This CLI runs in its own process. The imported function reads its
    # limit in ferry_cell. No checkpoint, file or other setting is patched.
    assert ferry_cell.HOLD==HOLD==8
    try:
        ferry_cell.HOLD=DURATION
        yield
    finally:
        ferry_cell.HOLD=HOLD


def new(old,path):
    receipt=path/"result.json"
    complete=json.loads(receipt.read_bytes())
    assert complete["config"]==signature(old) and old["retain"]==HOLD==8
    assert complete["panels"]=={s:digest(path/(s+".json")) for s in SCENES}
    a=dict(old)
    a.update(parent_run=digest(receipt),control=signature(old),retain=DURATION,
             intervention=digest(Path(__file__)))
    return a


def checked(file,data):
    if not file.exists():
        store(file,data)
    assert json.loads(file.read_bytes())==data


@torch.no_grad()
def run(root,f,i):
    actor,atlas,proof=runner(root,f,i)
    parent=directory(root,f,i)
    q=json.loads((parent/"settings.json").read_bytes())
    width=sum(z.numel() for layer in actor.net.initial(1) for z in layer)
    assert q==setup(f,i,proof,width)
    net,r=restore(parent,PRIMARY,i,signature(q))
    other=previous(root,f,i)
    old=json.loads((other/"settings.json").read_bytes())
    assert old==plan(q,r)
    cfg=new(old,other)
    out=place(root,f,i)
    out.mkdir(exist_ok=True)
    checked(out/"settings.json",cfg)
    with longer():
        for k in SCENES:
            panel_test(actor,net,atlas,k,out,cfg)
    assert ferry_cell.HOLD==8
    checked(out/"result.json",dict(config=signature(cfg),panels={k:digest(out/(k+".json")) for k in SCENES}))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=BODIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    run(a.root,a.family,a.seed)
