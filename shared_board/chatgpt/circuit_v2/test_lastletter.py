"""LASTLETTER. Cover stopping, common-prefix faults and exact sign substitutions."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lastletter_run import cell as c,LOCK,study


def test():
    study.old.old.configure()
    assert not sys.flags.optimize and c.lock()==LOCK
    rows=c.deck("shared")[:10]
    x=torch.stack([torch.from_numpy(c.body.voltage(r.target[0])) for r in rows])
    s=c.State(torch.zeros(len(rows),32),x[:,None].repeat(1,4,1))
    q=torch.zeros(len(rows))
    p=torch.zeros(len(rows),6)
    p[:,2]=1.
    fit={"joint":torch.arange(21).double()}
    t,end,where=c.signs(x,q)
    assert [len(r.target[0]) for r in rows]==end.tolist() and not where.any()
    for k in c.LATE:
        m=c.intervene(s,rows,k)
        v=m.values[:,0]
        assert torch.equal(v[:,:12],x[:,:12])
        a,_,_=c.votes(p,x,fit,q)
        b,f,g=c.votes(p,v,fit,q)
        assert torch.equal(a["first"],b["first"])
        if k in ("third_missing","tail_missing"):
            assert f.eq(2).all() and g.eq(2).all()
        if k=="strong":
            assert c.lesson.spell(v)==[r.alternative for r in rows]
            assert torch.equal(a["weakest"],b["weakest"])
    y=x.clone()
    y[:,-6:]*=.01
    t,_,low=c.signs(y,q)
    assert not low.any() and t["padding"].abs().max()<.02
    print("LASTLETTER synthetic checks",c.lock())


if __name__=="__main__":
    test()
