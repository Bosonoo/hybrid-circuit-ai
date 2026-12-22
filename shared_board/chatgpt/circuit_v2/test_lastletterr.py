"""LASTLETTERR. Check labels stay out and the appended column is a real charge."""
from pathlib import Path
import sys
from dataclasses import replace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lastletterr_run import LOCK,cell,study


@torch.inference_mode()
def test():
    assert not sys.flags.optimize and cell.lock()==LOCK
    study.old.old.configure()
    torch.manual_seed(722)
    rows=cell.deck("family")[:16]
    for kind in ("circuit","gru"):
        net=cell.body.Cell(kind)
        s,c=cell.experience(net,rows)
        ref=cell.prior.state(net,rows)
        assert all(torch.equal(a,b) for a,b in zip(ref,s,strict=True))
        sham=[replace(r,target=rows[(j+2)%16].target,shown=r.twin) for j,r in enumerate(rows)]
        z,y=cell.experience(net,sham)
        assert torch.equal(y,c) and torch.equal(z.values,s.values)
        p,v=cell.language(net,rows,s)
        w={k:torch.randn(30,dtype=torch.float64) for k in cell.LEARN}
        old={"joint":torch.randn(21,dtype=torch.float64)}
        calls,x=cell.choose(p,v,c.repeat_interleave(5,0),w,old)
        a,t=cell.language(net,sham,z)
        chosen,level=cell.choose(a,t,y.repeat_interleave(5,0),w,old)
        assert torch.equal(level,x) and all(torch.equal(z,chosen[k]) for k,z in calls.items())
        assert ((x>=0)&(x<=1)).all()
        lines=[r.history[0] for r in rows]
        current,new=cell.tick(net,s,c,lines,cell.body.SELF)
        inputs,vals=cell.observe(lines)
        # The scalar trace obeys the same charge law as a new value column.
        z,a=net.sense(inputs)
        traced=net.charge(z,a,inputs[:,:,-1:],cell.body.SELF,cell.State(s.volts,c.unsqueeze(2)))
        assert torch.allclose(new,traced.values.squeeze(2),rtol=0.,atol=5.e-7)
        assert torch.equal(current.volts,traced.volts)
    reference=cell.old.case.practice
    cell.old.case.practice=lambda i:[next(reference(i))]
    try:
        w,stats=cell.teach(net,torch.zeros(32),1)
        packet=dict(weights={k:v.tolist() for k,v in w.items()},**stats)
        assert packet["coefficient_count"]==30
    finally:
        cell.old.case.practice=reference
    print("LASTLETTERR parity, labels, trace",LOCK)


if __name__=="__main__":
    test()
