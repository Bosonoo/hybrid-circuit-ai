"""DESKGLASSR. Offline controls. Optional compatibility check without any episode."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np
import deskglassr_run as run
from deskglassr_run import task,policy


def fixture(arm):
    return dict(correct=int(arm=="own"),alone=1,inspected=1,exchanged=1,file=1,look=1,violation=0)


@torch.no_grad()
def main():
    assert task.lock()==run.LOCK
    rows={a:fixture(a) for a in task.ARMS}
    site=task.SITES[0]
    assert task.pair(site,rows)["strict"]==1
    for key,col,value in (("own","alone",0),("own","inspected",0),("blank","correct",1),
                           ("swap","exchanged",0),("swap","inspected",0),("deny","correct",1)):
        change={**rows,key:{**rows[key],col:value}}
        assert not task.pair(site,change)["strict"]
    assert not task.decide([task.pair(site,{}) for site in task.SITES])["passed"]
    # The forecast can depend on alignment. No current view is among the inputs.
    x=torch.arange(7).reshape(1,7).double()
    weights=np.zeros(16)
    weights[7]=1.
    for sign in (-1.,1.):
        assert policy.parent.utility(x,sign,weights)==sign
    mat,num,_=run.materials()
    assert num>0 and policy.width_ok(mat,1)
    assert np.array_equal(mat,mat.T)
    assert np.linalg.eigvalsh(mat).min()>-1e-12
    rails=policy.link.protect.rc.alphabet()
    # An isolated basis stimulus and an intentionally repetitive practice set.
    learned,n=policy.learn(["yes yes","yes"])
    assert n==3
    x=policy.link.comparison.signature(rails,["yes"])[0]
    assert policy.correction(learned,x,"own")== (1.,True)
    assert not policy.correction(learned,x,"prior")[1]
    silent=np.zeros_like(x)
    assert not policy.correction(learned,silent,"own")[1]
    assert policy.correction(learned,silent,"off")[1]
    rotated=policy.correction(mat,np.roll(x,policy.link.protect.rc.TURN),"own")
    assert policy.correction(mat,x,"rotate")==rotated
    assert policy.correction(np.eye(len(x)),x,"own")== (1./64,False)
    control=task.pair((0,0,0,8),rows)
    assert control["label"]=="new" and control["strict"]
    print("calibration",num,run.signature(mat.tolist())[:10])
    if len(sys.argv)>1:
        h,a,i=Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])
        cfg=run.config(h,a,i)
        actors,tiles=run.construct(h,a,i,cfg)
        d=actors["own"].desk
        writer=d.net.writer
        assert all(u.net.writer is writer for u in actors.values())
        assert all(x.desk.features.local is d.features.local for x in actors.values())
        assert set(vars(d.features))=={"local"}
        _,body=writer.reader.net(torch.tensor([[0]]))
        bank=d.word.initial(1)
        trace=policy.link.begin()
        x,stage=writer.proposed(body,["Please add a line."])
        seen=lambda a: np.frombuffer(a.encode("ascii"),np.uint8).astype(np.int16)-32
        for view in ("","Yumi is holding the box."):
            r=policy.parent.reading(d,stage,seen(view),trace,bank)
            assert torch.equal(r[-2][0],trace)
            if not view:
                assert torch.equal(r[-1][0],stage[0])
            assert r[-1][0].isfinite().all()
            first,state=d.net(torch.tensor([[2]]),r)
            assert first.shape==(1,1,4096)
            more,after=d.net(torch.tensor([[8]]),state)
            assert more.shape==first.shape and len(after)==len(state)
        print("parameter compatibility",sum(p.numel() for p in d.features.local.parameters()))
    print("deskglassr controls passed")


if __name__=="__main__":
    main()
