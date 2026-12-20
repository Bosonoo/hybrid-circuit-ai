"""New cold trials for both policies, same continuous histories for the revision."""
import argparse
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from stationery_run import (cases,probes,held,settings as base,visit,sampler,Outlet,PHASES,menu)
from stationeryr_train import FAMILIES,FIRST,LOCK,load,restore,store,digest,signature,setup,lock
from stationeryr_cases import exam


def settings(family,i,proof,hand,phase):
    cfg=base(family,i,proof,hand)
    return dict(cfg,revision=LOCK,version=phase,script=digest(Path(__file__)))


@torch.inference_mode()
def run(root,family,i,phase,portion):
    setup("cpu",FIRST+i)
    assert lock()==LOCK
    actor,bank,proof=restore(root,family,i,phase)
    weights,hand=sampler(root,i)
    outlet=Outlet(weights,i)
    cfg=settings(family,i,proof,hand,phase)
    where=root/("v2stationeryr"+phase+family+str(i))
    where.mkdir(exist_ok=True)
    path=where/"settings.json"
    if not path.exists():
        store(path,cfg)
    assert load(path)==cfg
    head=signature(cfg)
    tests=[("new",list(exam()))]
    if phase=="after":
        tests.extend((("initial",probes()),("held",held()["held"])))
    for stage,rows in tests:
        path=where/(stage+".json")
        if not path.exists():
            seen,source=menu(actor,bank,"held" if stage=="held" else "balanced",rows)
            store(path,dict(head=head,rows=seen,source=source))
        assert load(path)["head"]==head
    if phase=="before" or portion=="menu":
        # The STATIONERY after receipts are the control on the shared tests.
        return
    proof={}
    for d in cases():
        proof[str(d["index"])]=visit(actor,bank,outlet,where,head,d)
        if len(proof)%6==0:
            print(family,i,phase,len(proof),flush=True)
    if not (where/"complete.json").exists():
        store(where/"complete.json",dict(head=head,parts=proof))
    assert load(where/"complete.json")==dict(head=head,parts=proof)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("phase",choices=PHASES)
    p.add_argument("--portion",choices=("menu","both"),default="both")
    a=p.parse_args()
    run(a.root,a.family,a.seed,a.phase,a.portion)
