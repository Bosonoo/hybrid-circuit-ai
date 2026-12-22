"""Independent signs, gates and reconstruction tests on synthetic readers."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from parenthesis_run import LOCK,task,cell,study


@torch.inference_mode()
def test():
    assert task.check()==LOCK
    study.old.old.configure()
    rows=task.new_cases("same")[:8]
    scope=cell.target(rows)
    m=cell.signed(scope[0],scope)
    assert m.eq(1.).all()
    v=scope[0].clone()
    stop=len(rows[0].target[2])*6
    v[0,2,stop]=-v[0,2,stop]
    assert cell.signed(v,scope)[0,2]<0
    raw=scope[0].clone()
    raw[~scope[1]]=-raw[~scope[1]]
    assert torch.equal(cell.signed(raw,scope),m)
    for kind in ("circuit","gru"):
        torch.manual_seed(77)
        net=cell.body.Cell(kind)
        base=cell.state(net,rows)
        stamp=cell.identity(base)
        for n,last,h,y,add,err in cell.relax(net,base,"person"):
            assert len(add)==n and err<cell.TOL
            assert torch.allclose(last.values,y+sum(add).float(),atol=cell.TOL,rtol=0)
            cuts=dict(cell.interventions(base,last,y))
            assert cuts["old_letters"].values is base.values and cuts["old_letters"].volts is last.volts
            assert torch.equal(cuts["row1"].values[:,1],base.values[:,1])
            assert torch.equal(cuts["row1"].values[:,2],last.values[:,2])
        assert cell.identity(base)==stamp
        z=cell.sense(net,rows)
        p,v=cell.decode(net,z,last)
        compare=[task.replace(t,target=t.target[::-1],shown="Hello") for t in rows]
        fake=cell.state(net,compare)
        assert cell.identity(fake)==stamp and torch.equal(z,cell.sense(net,compare))
        data=cell.score(net,dict(joint=torch.zeros(21).double()),rows,scope,[""]*8,p,v)
        decoded=np.array(cell.lesson.spell(v)).reshape(8,5)
        assert np.array_equal(data["letters"].numpy(),decoded==np.array([q.target for q in rows]))
    print("Spelling stops, signed sum, voltage independence, row controls, privacy fixture",LOCK)


if __name__=="__main__":
    test()
