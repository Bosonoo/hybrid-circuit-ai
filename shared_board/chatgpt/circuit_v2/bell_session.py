"""V2BELL R. Reuse the same policy inputs on paired development and transfer worlds."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import bell
from bell_retry import Retry
import bell_test as b
import bell_world as w
import checkpoint as ck
from fit_mature import parent_check
import release
from runtime import tensors
from trainer import now
from visit_full import write,fp


ORIGIN={"dev":w.ORIGIN,"transfer":21700711}


class Pending:
    """Observe the first unspent contact. No intervention in the saved experiment."""
    def __init__(self,root,sha):
        self.folder=root
        self.sha=sha
        self.cut=None
        self.marks=[]
        self.active=False
        self.n=0

    def __call__(self,panel,j,k,state,body,obs,record):
        if len(self.marks)==10:
            return
        if not self.active and k+10<=panel.ms.shape[1] and bool((state.timing[:,-2:]>.5).any()):
            self.n=int((state.timing[:,-2:]>.5).sum())
            archived=dict(panel=j,k=k,proof=w.proof(panel),state=b.stamp((state,body)),
                      values=tuple(tensors(state)),body=tuple(body))
            self.cut=write(self.folder,"pending",archived)
            self.active=True
        if self.active:
            self.marks.append(b.stamp((obs,*record)))
            if len(self.marks)==10:
                ck.record(self.folder/"pending_cut.json",dict(source=self.sha,file=self.cut,sha256=fp(self.cut),
                       future=self.marks,pending=self.n,clock=j,k=k-9))


@torch.no_grad()
def run(o):
    ck.initialise(1)
    release.legacy().cl.FAST["on"]=False
    net,d=assembly.load(o.checkpoint,o.device)
    net.requires_grad_(False).eval()
    net.core.refresh()
    retry=isinstance(net,Retry)
    parent=type(net) is bell.RoundTrip
    assert parent or isinstance(net,bell.Bell)
    arm="base" if parent else net.kind
    proof=parent_check(o.checkpoint,"roundtrip.json" if parent else arm+".json")
    seed=net.core.seed
    assert proof["seed"]==seed and d["config"]["stage"]==proof["stage"]
    root=ck.private(o.name)
    root.mkdir(exist_ok=False)
    meta=dict(seed=seed,checkpoint=o.checkpoint,sha256=proof["sha256"],arm=arm,device=o.device,delay=retry,
             origin=ORIGIN[o.split],split=o.split,practice=False,usd=0.,updates=0,os_input=False,guard=False)
    ck.record(root/"settings.json",dict(**meta,sources=ck.source(),previous=o.previous,at=now()))
    if o.previous:
        control=ck.private(o.previous)
        ref=json.loads((control/"bell_session.json").read_bytes())
        assert all(ref[k]==v for k,v in meta.items())
        assert not parent
        b.restore(net,root,o.previous,meta,o.device)
        if ref["cut_pending"]:
            b.restore(net,root,o.previous,meta,o.device,"pending_")
        return
    runner=None
    if o.device=="cuda" and not getattr(o,"eager",False):
        from bell_graph import Runner
        if getattr(o,"blocks",False):
            from bell_blocks import Blocks
            runner=Blocks(b.step,b.stamp)
        else:
            runner=Runner(b.step,b.stamp)
    observer=Pending(root,proof["sha256"]) if retry else None
    readings=[]
    started=time.perf_counter()
    for j in range(4):
        panel=w.deck(j,o.device,meta["origin"])
        for case in (("pair","plain") if parent else w.CASES):
            readings.append(b.evaluate(net,panel,j,case,root,meta,j==0 and case=="pair" and not parent,
                                         observer if case=="pair" else None,runner))
    if runner:
        ck.record(root/"graph.json",dict(blocked=runner.blocked,audit=runner.audit,layout=type(runner).__name__))
        if not runner.blocked:
            assert all(z["compared"]==10 and z["replayed"]==r["ticks"]
                       for z,r in zip(runner.audit,readings,strict=True))
    ck.record(root/"bell_session.json",dict(**meta,readings=readings,seconds=time.perf_counter()-started,
              cut_pending=bool(observer and observer.active and len(observer.marks)==10)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--name",required=True)
    parser.add_argument("--split",choices=tuple(ORIGIN),required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--previous")
    execution=parser.add_mutually_exclusive_group()
    execution.add_argument("--eager",action="store_true")
    execution.add_argument("--blocks",action="store_true")
    run(parser.parse_args())
