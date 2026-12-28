"""UPSTAGE. Direction, bounds, non-mutating interventions and restart controls."""
from pathlib import Path
import sys,io
sys.path.insert(0,str(Path(__file__).resolve().parent))
import upstage_run as r
from upstage_cell import torch,measure,fit,level,advance,SIZE,ARMS


def test():
    torch.manual_seed(44124)
    torch.set_num_threads(1)
    assert r.pin(r.tuition.course())==r.PRACTICE and r.example.seal()==r.FIX
    trials={r.visit(z,p)[0][:-1]for z in r.deck()[48:]for p in r.PANEL}
    assert all(k not in trials for pair in r.tuition.course()for k in pair)
    low=torch.zeros(48,SIZE)
    high=low.clone()
    high[:,0]=1.
    axis=fit(high,low)
    assert level(high,axis).eq(1.).all()and level(low,axis).eq(0.).all()
    params=r.fingerprint(axis)
    def live(x):
        u=torch.rand(12,28357)
        u[:,:2*SIZE].view(12,12,2,640)[:,:,0]=x[:12].view(12,12,640)
        return u,torch.rand(12,64,256),torch.rand(12,224),torch.rand(12,64,64)
    s=live(low)
    stamped=r.fingerprint(s)
    z=low.new_zeros(12)
    y,a,b=advance(live(high),z,axis,"carry")
    assert a.eq(1.).all()and b[:,2].eq(0.).all()
    for arm in ARMS:
        q,x,v=advance(s,a,axis,arm)
        assert torch.allclose(x,z+.95)and torch.equal(q[0][:,15360:],s[0][:,15360:])
        assert all(w is u for w,u in zip(q[1:],s[1:],strict=True))
        online=measure(q)
        if arm=="turned":assert online[:,307].eq(.95).all()and not online[:,0].any()
        if arm=="carry":assert online[:,0].eq(.95).all()
        if arm=="immediate":assert online[:,0].eq(1.).all()
        if arm=="off":assert r.fingerprint(q)==stamped
        assert r.fingerprint(s)==stamped
    # A strong residual must neither wrap nor grow beyond one.
    q=live(low);q[0][:,0]=.7
    y,x,v=advance(q,a,(axis[0],axis[1]+1.),"carry")
    assert measure(y)[:,0].eq(1.).all()and v[:,-1].eq(1).all()
    memory=io.BytesIO()
    torch.save((s,a,axis),memory)
    memory.seek(0)
    start=torch.load(memory,weights_only=True)
    assert r.fingerprint(advance(*start,"carry"))==r.fingerprint(advance(s,a,axis,"carry"))
    assert r.fingerprint(axis)==params
    print("UPSTAGE practice, controls, overflow, rotation and replay checked")


if __name__=="__main__":test()
