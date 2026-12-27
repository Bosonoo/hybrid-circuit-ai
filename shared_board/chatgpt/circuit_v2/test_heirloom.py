"""HEIRLOOM. A spelling stops with its terminal. No anchor over a story or a silence."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import heirloom_report as report
import heirloom_counts as scores
from heirloom_teach import torch,brief,match,margin
from heirloom_train import history
from heirloom_counts import pin


def check():
    row=torch.tensor([0,0,0,0,0,1,1,1,1,2,2])
    request=torch.tensor([0,0,0,1,1,0,1,1,1,1,1])
    g=torch.tensor([2,3,1,0,1,1,8,0,1,14,1])
    sel=brief(row,request,g)
    assert sel.tolist()==[True]*3+[False]*6+[True]*2
    torch.manual_seed(4273)
    a=torch.randn(len(g),17,requires_grad=True)
    old=a.detach().clone().requires_grad_(True)
    loss=match(a,old,sel)
    assert loss==0
    with torch.no_grad():
        old[:,1]-=2.
        old[~sel]=0.
    before=margin(a,g,sel)
    loss=match(a,old,sel)
    assert loss>0
    loss.backward()
    assert old.grad is None and not a.grad[~sel].abs().any()
    assert (a.grad[sel,1]>0).all()
    assert margin(a-a.grad,g,sel)>before
    assert torch.isclose(loss,match(a+7.,old-7.,sel))
    for i in range(1,4):
        f,=scores.original("fits","linked")[i,]
        assert pin(scores.original("steps","linked")[i,])==f["series"]
    print("HEIRLOOM. Terminal selection, score shifts, teacher removal and course checks passed.")


if __name__=="__main__":
    check()
    if len(sys.argv)>1:
        for i in range(1,4):
            course,briefing=history(Path(sys.argv[1]),i)
            print(i,briefing["joint"][:12]if "joint"in briefing else briefing["fit"][:12],len(course["tape"]))
