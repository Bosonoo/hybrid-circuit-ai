"""PAPERKEYR. A single changed projection where the actor reads visible text in Files."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nearline_draft as paper
import paperkey_build as prior
import paperkey_run as original
from paperkey_build import parts,kind,digest,read,task
from nearline_draft import study,cell,body

ARMS=("select","without","first")
CODE=(*original.CODE,*study.CODE,"nearline_draft","paperkeyr_build","paperkeyr_run")


class Reader(body.Cell):
    def __init__(self,parent,mode,weights):
        assert mode in ("first","joint")
        super().__init__(parent.kind)
        self.load_state_dict(parent.state_dict(),strict=True)
        self.register_buffer("page",weights)
        self.mode=mode
        self.eval().requires_grad_(False)

    def inspect(self,x,values):
        # The same location is used by the letter and piece channels.
        return cell.display(self,x,values,self.mode,self.page)


def folder(h,a,i,arm):
    return h/("v2paperkeyr"+arm+a+str(i))


def source(h,a,i,load=read):
    p=paper.folder(h,a,i)
    spec=load(p/"settings.json")
    expected=paper.config(h,a,i,load)
    assert expected["torch"].split("+")[0]==spec["torch"].split("+")[0]
    assert spec==dict(expected,torch=spec["torch"])
    assert load(p/"restart.json")==dict(result=digest(p/"result.json"),records=28)
    assert spec["model"]==kind(a)
    t=study.folder(h,i,spec["model"])
    return digest(p/"restart.json"),digest(t/"fit.json")


def construct(h,a,i,arm):
    assert arm in ARMS
    _,seal=source(h,a,i)
    path=study.folder(h,i,kind(a))/"fit.json"
    assert digest(path)==seal
    w=None if arm=="first" else torch.tensor(read(path)["heads"]["joint"]["contact"])
    assert w is None or (w.shape==(32,) and torch.isfinite(w).all())
    models,tiles,info=prior.construct(h,a,i)
    pair="select" if arm=="first" else arm
    prior_slow=models[pair,"own"].desk.slow
    seen=Reader(prior_slow,"first" if arm=="first" else "joint",w)
    assert all(torch.equal(v,seen.state_dict()[k]) for k,v in prior_slow.state_dict().items())
    active={}
    for edge in ("own","deny"):
        actor=models[pair,edge]
        assert actor.desk.slow is prior_slow
        actor.desk.slow=seen
        active[arm,edge]=actor
    return active,tiles,info
