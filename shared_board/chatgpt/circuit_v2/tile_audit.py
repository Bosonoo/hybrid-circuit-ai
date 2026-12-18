"""Compare each row with the actual physical key effect after a fresh replay.

This audit runs entirely after the lesson. No expected glyph enters the
scored transition. The registered count at threshold .5 is also preserved.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from echo_world import make
from paper_window import Pad
from proofread import BATCH,CHECK,cards
from trainer import now
from visit_full import fp


EXPECTED=("learn","sham","stale","shuffled")
TOL=1.e-5


def expected(atlas,weights,letters,task):
    # Rebuild the sheet in key order rather than presentation order.
    code=torch.where(task.rewire[:,None],(letters+7)%95,letters)
    alpha=atlas[task.style[:,None],code]
    level=task.gain[:,None,None,None]
    cell=(1.-level)*.5+alpha*level
    value=(cell-cell[:,:,0].sort(2).values[:,:,3,None,None]).abs()
    value=value/value.amax((2,3),keepdim=True).clamp_min(.025)
    panels=value.unfold(2,4,4).unfold(3,4,4).reshape(len(code),64,8,16)
    reference=.1+.9*(panels*weights).sum(-1)
    return torch.where((task.mark&~task.delay)[:,None,None],reference,0.)


def recount(net,state,saved,replayed):
    stats=saved["stats"]
    live=state.live.recent.reshape(BATCH,64,8)
    device=live.device
    pad=Pad(device)
    variant=saved["variant"]
    task=make(pad,saved["salt"],2,variant,n=BATCH)
    ids=torch.tensor([ord(c)-32 for c in pad.charset[1:]],device=device)
    goal=expected(pad.atlas,net.tile_basis,ids[None].expand(BATCH,-1),task)
    test=torch.tensor(replayed["trace"],device=device)
    exact=test[:,:,1].reshape(BATCH,64,6).amax(2)
    matching=(exact==task.copies).all(1)
    distinct=(exact.sort(1).values==ids.sort().values[None]).all(1)
    changed=test[:,:,7].bool()
    edges=test[:,:,0].bool()
    writes=torch.zeros_like(edges)
    if variant in ("learn","shuffled"):
        writes[:,1:]=edges[:,:-1]
    delta=(live-goal).abs().amax(2)
    present=(live!=0).any(2)
    magnitude=live.norm(dim=2)
    big=magnitude>.5
    count=int(big.sum())
    desired=0 if variant in ("sham","stale") else BATCH*64
    twins=(live[:,:,None]-live[:,None]).abs().amax(3)<=TOL
    duplicated=twins.sum(-1)>1
    same=bool(saved==replayed)
    result=dict(variant=variant,old=count,total=delta.numel(),active=int(present.sum()),
       low_active=int((~big&present).sum()),expected=desired,matched=int((delta<=TOL).sum()),
       maximum=float(delta.max()),missing=int((goal.any(2)&~present).sum()),
       duplicated=int((duplicated&present).sum()),distinct=int(distinct.sum()),
       correct=int(matching.sum()),wrong_write_tick=int((writes!=changed).sum()),
       old_passed=stats["passed"],tape=saved["trace"]==replayed["trace"],
       end_match=saved["entered"]==replayed["entered"],reproduced=same)
    result["verified"]=bool(same and matching.all() and distinct.all() and count==stats["assigned"] and
          not result["wrong_write_tick"] and int(present.sum())==desired and result["maximum"]<=TOL
          and stats["complete"]==BATCH and stats["changed"]==desired)
    rows=[]
    for j,code in enumerate(ids.tolist()):
        rows.append(dict(code=code+32,before=int(big[:,j].sum()),active=int(present[:,j].sum()),
              minimum=float(magnitude[:,j].min()),peak=float(magnitude[:,j].max()),
              duplicate=int((duplicated[:,j]&present[:,j]).sum()),gap=float(delta[:,j].max())))
    return dict(summary=result,rows=rows,origin=saved["origin"],digest=saved["entered"],
               final=replayed["entered"],sensor=type(net.retina).__name__)


@torch.no_grad()
def run(a):
    folder=ck.private(a.previous)
    meta=json.loads((folder/"settings.json").read_bytes())
    assert meta["origins"]==[CHECK] and meta["split"]=="check" and meta["face"]==2
    assert fp(meta["checkpoint"])==meta["digest"]
    net,data=assembly.load(meta["checkpoint"],meta["device"])
    assert data["config"]["stage"]==meta["stage"] and net.core.seed==meta["seed"]
    selected=tuple(a.tests)
    stored=[folder/f"feedback_{CHECK}_{k}.json" for k in selected]
    for file in stored:
        assert file.is_file(),file.name
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(checkpoint=meta["checkpoint"],digest=meta["digest"],
        previous=a.previous,device=meta["device"],seed=meta["seed"],at=now(),os_input=False,
        usd=0,privileged=True,tolerance=TOL,tests=selected,sources=ck.source()))
    for k,path in zip(selected,stored,strict=True):
        initial=json.loads(path.read_bytes())
        assert initial["origin"]==CHECK and initial["variant"]==k
        state,replay=cards(net,meta["device"],CHECK,k)
        d=recount(net,state,initial,replay)
        ck.record(out/("audit_"+k+".json"),d)
        print(d["summary"],[q["code"] for q in d["rows"] if q["active"]>q["before"]],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--previous",required=True)
    p.add_argument("--tests",choices=EXPECTED,nargs="+",default=EXPECTED)
    run(p.parse_args())
