"""Reproduce a refused FOLIO window switch without changing its scored path."""
from pathlib import Path
from unittest.mock import patch
import sys
import json
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import atlas_test
import postmark_test as original
from break_test import deadline,engaged
import checkpoint
import contract


def snapshot(body,take):
    down=engaged(body)
    initial=tuple(v.clone() for v in body)
    _,idle=deadline(type(body)(*initial))
    assert not bool(engaged(idle).any() or idle.residual.any() or idle.displacement.any())
    assert all(torch.equal(u,v) for u,v in zip(initial,body,strict=True))
    return dict(n=len(down),held=int(down.sum()),after=int(engaged(idle).sum()),
                keys=[[int(take[i]),int(k)] for i,k in body.keys.nonzero().tolist()],
                buttons=[[int(take[i]),int(k)] for i,k in body.buttons.nonzero().tolist()])


def run(seed):
    source=f"v2folio{seed}/u001000.pt"
    root=f"v2atlasfolio{seed}p00"
    folder=checkpoint.private(root+"join")
    # An earlier aborted folder remains a permanent record. Never reuse it.
    if folder.exists():
        if list(folder.glob("join_*.json")):
            raise FileExistsError("completed join")
        root_out=f"v2safefolio{seed}p00join"
    else:
        root_out=root+"join"
    out=checkpoint.private(root_out)
    if out.exists():
        raise FileExistsError("previous evidence")
    log={}
    class Observer(original.ReturnTrial):
        def observe(self,when,state,take=None):
            super().observe(when,state,take)
            rows=self.sites[when]["ids"]
            log[when]=snapshot(state.body,rows)

    args=["atlas_test.py","--name",root_out,"--previous",root+"cut","--checkpoint",source,
          "--device","cuda","--panel","0"]
    failed=False
    with patch.object(original,"ReturnTrial",Observer),patch.object(sys,"argv",args):
        try:
            atlas_test.main()
        except RuntimeError as exc:
            if str(exc)!="Cannot begin new window with held devices" or not any(r["held"] for r in log.values()):
                raise
            failed=True
    settings=json.loads((out/"settings.json").read_bytes())
    assert settings["checkpoint"]==source and settings["panel"]==0 and settings["seed"]==seed
    record=dict(seed=seed,source=source,checkpoint=settings["digest"],previous=settings["previous"],
                panel=0,refused=failed,originals=log,ordinary_keys=contract.K,actuation=False)
    checkpoint.record(out/"boundary.json",record)
    print("refusal",failed,[(k,v["held"],v["after"]) for k,v in log.items()])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    run(p.parse_args().seed)
