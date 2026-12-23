"""STAGECRAFT. Repeat SEAFOLD generation using a verified small author on CPU."""
from pathlib import Path
from time import monotonic
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_read as r
import stagecraft_fit as b
from seafold_wire import read,digest,write,stamp,flat


@torch.no_grad()
def run(h,a,i,phase):
    assert phase in ("exam","replay")
    t0=monotonic()
    net,cfg,fit=b.load(h,a,i)
    p=b.folder(h,a,i)
    x=b.pack.prompts(h,i)
    guard=torch.tensor(x["legal"],dtype=torch.bool)
    roll=torch.tensor(x["noise"],dtype=torch.float64)
    assert guard.shape==(4096,)and roll.shape==(192,24)and guard[3] and guard[:8].sum()==1
    clock=r.Clock(net,"cpu")
    ready=monotonic()
    repeat=phase=="replay"
    out={}
    for idx in reversed(r.EXAM) if repeat else r.EXAM:
        b.check(h)
        data=r.examine(clock,guard,x,idx,roll,False)
        f=r.part(idx)
        if repeat:
            assert data==read(p/f)
        else:
            write(p/f,data)
        out[f]=digest(p/f)
        if len(out)in(1,6,12,18):
            print(a,i,phase,len(out),clock.ticks,round(monotonic()-t0,2),flush=True)
    assert flat(net)==fit["all"]
    proof=dict(queries=stamp(x),trained=fit["all"],fit=digest(p/"fit.json"),
         reader=digest(Path(__file__)),steps=clock.ticks,fields=clock.buf.size(1),
         clock=clock.proof,results=out)
    if repeat:assert proof==read(p/"exam.json")["proof"]
    write(p/(phase+".json"),dict(proof=proof,ready=ready-t0,wall=monotonic()-t0))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
