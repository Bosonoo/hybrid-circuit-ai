"""FERRULE. CPU-only, frozen counterfactual branches, no fitting or action.

All substitutions happen in the examiner. Only the ordinary arm is unassisted.
The released 64 channels are constant while the current reply is being emitted.
"""
from pathlib import Path
from time import monotonic
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rattan_exam as e
from rattan_exam import w,r,c,t,check,free
from foreshadow_cases import HELD
from local_headroom import wait_disk

PARTS=tuple(("later",k,g)for k in range(4)for g in range(3))
HISTORY=("first","second","aside")
MODES=("story","sham","initial","update","unrelated","zero")
SPAN=slice(c.SIZE-c.LINKS,c.SIZE)


def block(clock,pair,mask,panel,k,g,rolls):
    take=[min(31,g*r.N+j)for j in range(r.N)]
    raw=[panel[32*k+y]for y in take]
    assert all(len(x)==4 for x in raw)
    dice=rolls[:,[HELD[y//4]for y in take]]
    state=None
    record=dict(n=min(r.N,32-g*r.N))
    assert record["n"]in (8,12)
    memory=[]
    for col,key in enumerate(HISTORY):
        lines=[x[col]for x in raw]
        assert all(row[-1]==2 and row[-2]==3 for row in lines)
        _,on=clock.advance(lines,state)
        record[key],state=r.answer(clock,mask,lines,state)
        assert r.freeze(on)==record[key]["start"]
        assert torch.equal(state[:,SPAN],on[:,SPAN])
        memory.append(on[:,SPAN].clone())
    before=r.freeze(state)
    lines=[x[3]for x in raw]
    story,end,p,part=r.issue(clock,mask,lines,state,dice)
    assert r.freeze(state)==before
    _,on=clock.advance([[2]]*r.N,p)
    assert r.freeze(on)==story["start"]
    own=on[:,SPAN].clone()
    assert torch.equal(end[:,SPAN],own)
    record.update(story=story,before=before,**part)
    currents={"story":own}
    # One intervention at the recurrent read. All other state is identical.
    # Propagate each branch freely including its own issued tokens.
    for mode,signal in zip(MODES[1:],(own,*memory,torch.zeros_like(own)),strict=True):
        prior=torch.cat((signal,p),1)
        assert torch.equal(prior[:,c.LINKS:],p)
        record[mode],done=r.answer(pair,mask,[[2]]*r.N,prior,dice)
        assert torch.equal(done[:,:c.LINKS],signal)
        if mode=="sham":
            assert torch.equal(done[:,c.LINKS:],end)
            assert all(record[mode][x]==story[x]for x in ("ids","bad"))
        currents[mode]=signal
    assert r.freeze(state)==before and r.freeze(p)==part["lead"]
    record["links"]={k:[r.freeze(t)for t in v] for k,v in currents.items()}
    assert record["links"]["story"]==record["links"]["sham"]
    return record


@torch.no_grad()
def run(h,i,phase):
    check(h)
    assert phase in ("exam","replay")and i in (1,2,3)
    wait_disk(h)
    begin=monotonic()
    live,book,extra,proof=e.source(h,i,"cpu","cpu","linked","full")
    clock=r.Clock(live,"cpu")
    pair=r.Clock(e.Intervention(live),"cpu")
    assert list(clock.layout[0])==[c.SIZE]and pair.buf.size(1)==clock.buf.size(1)+c.LINKS
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    dice=torch.tensor(book["noise"],dtype=torch.float64)
    assert tuple(dice.shape)==(192,24)
    proof.update(clock=clock.proof,twin=pair.proof,code=w.digest(Path(__file__)),
                 columns=clock.buf.size(1),records={})
    where=h/("v2ferrule"+str(i))
    assert where.resolve()==where
    where.mkdir(exist_ok=True)
    rev=phase=="replay"
    start=monotonic()
    for ix in (reversed(PARTS)if rev else PARTS):
        free(h)
        _,k,g=ix
        packet=block(clock,pair,mask,extra["later"],k,g,dice)
        path=where/r.name(ix)
        if rev or path.exists():assert w.read(path)==packet
        else:w.write(path,packet)
        proof["records"][path.name]=w.digest(path)
        print(i,phase,k,g,clock.ticks+pair.ticks,round(monotonic()-start,2),flush=True)
    proof.update(primary=clock.ticks,auxiliary=pair.ticks)
    assert w.flat(live)==proof["net"]and w.flat(live.writer)==proof["author"]
    if rev:assert proof==w.read(where/"exam.json")["proof"]
    t.write(where/(phase+".json"),dict(proof=proof,ready=start-begin,seconds=monotonic()-start))
    print("accepted",i,phase,len(proof["records"]),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
