"""Point pairs are stored as lists. Prime and pause stay byte identical."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
import sys
import os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scrollback_fit as fit
import scrollback_turn as turn
import storymark_run as author
from storymark_turn import gap,post,panel,ready,page,restore,packed,follow,w,desk,original,room
from scrollback_cell import ARMS
from scrollback_world import Desk

PHASES=("prime","again","exam","repeat")
STOPS=("now","erase","delayed","copy","closed","blank","swapped","hold","cancel")


import scrollback_run as base
from scrollback_run import scripts,paused,show,site
from storymark_io import signed,codec


def create(h,i,a,variant):
    if variant=="base":return base.create(h,i,a)
    assert variant=="relative"
    import scrollbackr_fit as revised
    net,info=base.create(h,i,a)
    net.compass,proof=revised.load(h,i,a)
    assert info["routing"]==proof["base"]
    info["initial_bundle"]=info.pop("bundle")
    info["routing"]=w.stamp(proof)
    info["consult"]=proof["models"][a]["after"]
    assert info["consult"]==sha256(fit.weights(net.compass)).hexdigest()
    info["bundle"]=w.stamp(info)
    return net,info


def branch(net,atlas,face,task,p,i,k,rev,book,donor,old):
    arr,log=book[k]
    after,words=old
    other,replies=book[donor]
    req,hold,_=author.cases.prompts(*author.ORDER[k])
    start=dict(seed=i,case=k,origin=original.stamp(arr),pause=original.stamp(after),
               donor=donor,peer=original.stamp(other),results={})
    alt=replies[2]["sent"]if len(replies)==3 and replies[2]["submitted"]else ""
    ticks=0
    for action in reversed(STOPS)if rev else STOPS:
        first=action in ("now","erase")
        val=show(net,atlas,face,task,hold if action=="hold"else req,arr if first else after,action,alt,rev)
        if val is not None:
            start["results"][action]=val
            ticks+=val["elapsed"]
    data=start["results"]
    if "delayed"in data:assert data["delayed"]==data["copy"]
    assert original.stamp(arr)==start["origin"]and original.stamp(after)==start["pause"]
    return signed(p,"click%02d"%k,start,rev),ticks


def run(h,i,a,stage,variant="base"):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert i in (1,2,3)and a in ARMS and stage in PHASES
    room(h)
    t=monotonic()
    prime=stage in PHASES[:2]
    rev=stage in PHASES[1::2]
    assert not prime
    root=site(h,i)
    path=site(h,i,a)if variant=="base"else h/f"v2scrollbackr{i}"/a
    path.mkdir(exist_ok=True)
    net,proof=create(h,i,a,variant)
    proof.update(codec=codec(),writer=w.digest(Path(__file__)),variant=variant)
    arm=author.site(h,i,"rc")
    atlas,finger=desk.surface.atlas(h)
    face=proof["face"]
    book=[author.data(arm,k,atlas)for k in range(8)]
    donor=author.donors(book)
    plan=[author.trials.panels(g)[j]for g,j in author.ORDER]
    proof.update(atlas=finger,desk=w.stamp(plan),records={},stops=list(STOPS),limit=turn.BROWSE,
                pen=turn.INK,quiet=turn.SETTLE,limit_text=turn.LIMIT)
    pr=w.read(root/"prime.json")["proof"]
    assert pr==w.read(root/"again.json")["proof"]and pr["files"]==scripts()
    proof["greet"]=w.stamp(pr)
    ticks=0
    for k in reversed(range(8))if rev else range(8):
        room(h)
        old=paused(root,k,book[k][0],atlas,pr)
        sealed,n=branch(net,atlas,face,plan[k],path,i,k,rev,book,donor[k],old)
        proof["records"][str(k)]=sealed
        ticks+=n
        print("SCROLLBACK",i,a,stage,k,n,round(monotonic()-t,2),flush=True)
    out=path/(stage+".json")
    if rev:assert proof==w.read(path/("prime.json"if prime else "exam.json"))["proof"]
    if out.exists():assert w.read(out)["proof"]==proof
    else:w.write(out,dict(proof=proof,ticks=ticks,seconds=monotonic()-t))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
