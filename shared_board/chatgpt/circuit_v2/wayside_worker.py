"""Read-only, frozen synthetic conversation checks on existing writer checkpoints.
Launch inside the existing sealed CROSSTOWN course. No trainer runs here.
"""
from pathlib import Path
import sys,os,gc,time,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import seafold_read as rr
import crosstown_fit as f
from seafold_read import w,freeze,answer,Clock
SAVES=(0,100,4000,8000,16000,24000,32000)


def produce(clock,mask,draws,group,again):
    before,branches=group
    first,state=answer(clock,mask,before,None)
    saved=freeze(state)
    tape=dict(first=first)
    for name in (("discuss","story")if again else ("story","discuss")):
        live=state.clone()
        replies=[]
        for j,lines in enumerate(branches[name]):
            roll=draws if name=="story" and j==0 else None
            response,live=answer(clock,mask,lines,live,roll)
            replies.append(response)
        assert freeze(state)==saved==first["end"]
        tape[name]=replies
    return tape


@torch.no_grad()
def job(path,d,seed,arm,src,order):
    assert seed in (1,2,3)and arm in ("open","matrix","nodecay","shuffle","tail","fresh","baretail")
    assert order in ("exam","repeat")
    other=order=="repeat"
    payload=w.read(src)
    draws=torch.tensor(payload["draws"],dtype=torch.float64)
    assert draws.ndim==2 and draws.shape[1]==12 and len(draws)<=4096
    cards=payload["cards"]
    assert len(cards)==2
    questions=w.read(path/"queries.json")
    mask=torch.tensor(questions["legal"],dtype=torch.bool)
    raw=w.read(d/"fit.json")
    protocol=raw["config"]["protocol"]
    assert protocol["arm"]==arm and protocol["seed"]==seed and raw["end"]==32000
    assert w.stamp(cards)==payload["passed"]
    net=f.k.create(path,seed,arm)
    assert w.flat(net)==protocol["initial"]
    names={k for k,v in net.named_parameters() if v.requires_grad}
    net.requires_grad_(False).eval()
    make=Clock(net,"cuda")
    record={}
    for step in SAVES:
        started=time.monotonic()
        meta=None
        if step:
            meta=w.read(d/f"step{step}.json")
            assert meta["step"]==step and meta["spec"]==w.stamp(raw["config"])
            assert meta["curve"]==w.stamp(raw["curve"][:step//25+1])
            z=f.load(d/f"step{step}.pt",meta["file"])
            assert all(meta[k]==v for k,v in z["receipt"].items())
            assert set(z["model"])==names
            for k,v in net.named_parameters():
                if k in names:v.copy_(z["model"][k])
            del z
            gc.collect()
        mark=w.flat(net)
        assert mark==(meta["full"]if step else protocol["initial"])
        if step==32000:assert mark==raw["whole"]
        out={}
        at=make.ticks
        for j in ((1,0)if other else (0,1)):
            out[str(j)]=produce(make,mask,draws,cards[j],other)
        assert mark==w.flat(net)
        record[str(step)]=dict(writer=mark,answers=out,ticks=make.ticks-at,signature=w.stamp(out))
        print("read",step,round(time.monotonic()-started,2),flush=True)
    return dict(arm=arm,seed=seed,source=w.digest(src),course=w.digest(d/"fit.json"),
                code=w.digest(Path(__file__)),reader=w.digest(Path(rr.__file__)),results=record)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    i=int(sys.argv[1])
    arm,phase=sys.argv[2:]
    root=Path(__file__).resolve().parent
    loc=root.parent/f"v2crosstown{i}"/arm
    result=job(root,loc,i,arm,root/"wayside.json",phase)
    dest=loc/("voice_"+phase+".json")
    if phase=="repeat":assert result==w.read(loc/"voice_exam.json")
    if not dest.exists():f.put(dest,result)
    assert result==w.read(dest)
    print("done",dest.stat().st_size,w.digest(dest),flush=True)
