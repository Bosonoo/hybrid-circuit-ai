"""Offline contract for the revised derivative and its unchanged served checkpoint.

Uses practice contacts only and reads no held answers.
"""
from pathlib import Path
import sys
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import credit_fit as f
import credit_run as r
import credit_scores as numeric
import credit_hold_scores as prior
import credit_roll_scores as books


def check(h,a,i):
    k="early"
    f.setup("cpu",f.SEED+i)
    legacy=f.detached_fit
    src,path=f.source(h,a,i)
    x,foils,course=f.data(h,i,k)
    cfg=f.method(h,a,i,k,src,course)
    assert cfg["baseline"]==f.signature(legacy.read(legacy.folder(h,a,i,k,"pre")/"settings.json"))
    assert set(r.scope("reference"))=={"remix"} and len(r.scope("early"))==8
    assert not r.prompts("remix")==r.prompts("return")
    for part in books.detached.PANEL:
        for draw in r.DRAWS:
            assert torch.equal(r.rolls(i,part,draw),books.detached.rolls(i,part,draw))
            if r.carry(part):
                assert torch.equal(r.starts(i,part,draw),books.detached.starts(i,part,draw))
    assert not torch.equal(r.starts(i,"remix",0),r.starts(i,"return",0))
    assert torch.equal(r.rolls(i,"remix",0),r.rolls(i,"remix",1))
    base=f.original(a,path,cfg,False)
    net=f.Practice(base,k,False)
    assert f.checksum(net)==cfg["start"]
    assert f.count(net)==cfg["total"] and f.count(net.trace)==cfg["added"]
    assert f.zero(net.trace,f.BATCH).numel()==f.BATCH*f.SIZE
    # Take one step of the practice loss containing an earlier write and
    # a second training block, without applying any update to the parameters.
    tokens=torch.from_numpy(x.astype("int32"))
    foil=torch.from_numpy(foils.astype("int64"))
    state=net.initial(2)
    e=f.zero(net.trace,2)
    states=[]
    # Enable the otherwise neutral return only in this flow fixture.
    with torch.no_grad():
        net.trace.send.weight.normal_(std=.01)
    for step in (1,2):
        net.zero_grad(set_to_none=True)
        t,y=f.piece(tokens,step)
        t,y=t[:2],y[:2]
        v=state[-1][0].requires_grad_(True)
        logits,z=net(t,state)
        normal,_=f.purpose(logits,y)
        special=f.paired(logits,y,foil[:2,(step-1)*f.TICKS+1:step*f.TICKS+1])
        (normal+cfg["alpha"]*special).backward()
        e,flow=net.trace.finish(e,v)
        assert torch.isfinite(flow).all() and torch.isfinite(e).all()
        states.append(float(flow[0]))
        state=f.detached(z)
    assert states[0]==0. and states[1]>0.
    # Checkpoint loading uses a plain writer with no training trace.
    writer=f.wrap(base,cfg,False)
    writer.load_state_dict(net.state_dict(),strict=True)
    assert not hasattr(writer.trace,"taps")
    assert f.checksum(net)==f.checksum(writer)
    with torch.inference_mode():
        left,p=net(t[:,:5],state)
        right,q=writer(t[:,:5],state)
        assert torch.equal(left,right)
        assert all(torch.equal(u,v) for l,b in zip(p,q,strict=True) for u,v in zip(l,b,strict=True))
    print(a,i,cfg["total"],cfg["start"],cfg["additional"],states,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=f.PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    check(**vars(cli.parse_args()))
