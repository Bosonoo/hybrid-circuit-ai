"""LIBRETTO. Numerical and boundary checks without the private writers."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from libretto_run import contacts,score,N,torch,c,EXAM
import longview_cell as live


def main():
    torch.set_num_threads(1)
    torch.manual_seed(75311)
    assert c.pin(c.cases())==EXAM
    # Distinct held cases sharing a true tool. Equal scores cannot be winners.
    train=[k%36 for k in range(N)]
    names=train+[0,1,2,3]
    a=torch.eye(36)[names]
    report,items=score(a,train,names)
    assert [r["pick"]for r in items]==[0,1,2,3]
    assert [r["conditional"]for r in items]==[0,1,2,0]
    assert report["practice_given"]==report["practice_full"]==N
    _,items=score(a*0,train,names)
    assert all(z["pick"]==z["conditional"]==-1 and z["gap"]==0 for z in items)
    goal=live.Goal(640,"steady",False)
    weight=torch.randn(4096,640)
    prefix=[0,1,81,82,90,3,2]
    other=[0,1,67,92,3,2]
    z=prefix+[52,8,3,1,10,12,3,2]
    with torch.no_grad():
        v,q,err=contacts(goal,weight,[prefix,other,z,[0,0,*prefix],other+[14,15,16,3,*prefix]],True)
        assert err<2.e-5 and v.isfinite().all()
        assert torch.allclose(v[0],v[3])and torch.allclose(q[0],q[4])
        assert not torch.equal(v[0],v[1])and not torch.equal(v[0],v[2])
    print("LIBRETTO tied, separate, packed and reset checks passed")


if __name__=="__main__":main()
