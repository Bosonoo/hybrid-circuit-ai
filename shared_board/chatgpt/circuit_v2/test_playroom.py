"""PLAYROOM. Pairs, item reversals, use of clean stops and no hidden goal labels."""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playroom_cases import ARMS,ITEMS,SET,order,work,extra,SPECIAL
from playroom_trials import play,seal
from playroom_teach import torch,targets,parts_loss,direct

TEST="02a8c2a792674da9fa2c5a97a7c206e8455d048837ab1e1ebba43c203aeb46e7"


def run():
    assert seal()==TEST
    for i in range(1,4):
        seen=Counter()
        for j in SPECIAL:
            m,a=work(i,j)
            item,_,_,cross,dual=order(i)[j]
            seen[item,cross,dual]+=1
            assert len(m)==len(a)==2
            for k in range(2):
                assert len(a[k])==3
                start,q,post=a[k]
                assert start==m[k][0]==m[1-k][0]
                assert post==m[k][-1]==m[1-k][-1]
                assert q[0]==m[k^cross][1][0]and q[1:]==m[k][1][1:]
                assert q[3][0]==item and q[3]==a[1-k][1][3]and q[4]==()
                assert a[k][1][1]!=a[1-k][1][1]
                assert q[3][1]not in q[0].split()
        for item in ITEMS:
            assert sum(seen[item,s,d]for s in (0,1)for d in (0,1))==20
            for d in (0,1):assert seen[item,0,d]==seen[item,1,d]>0
        print(i,"first exchange",order(i)[1][3],"histories",len(SPECIAL)*2)
    left,right=play("early"),play("late")
    for j,r in enumerate(left):
        assert r["role"]==right[j]["role"]and r["aim"]==right[j]["aim"]
        assert r["ask"]!=right[j]["ask"]and r["ask"]!=left[j^1]["ask"]
        assert Counter(r["ask"].split())==Counter(right[j^1]["ask"].split())
    idx=torch.tensor([0,1,2,3,4,2,3,2,3]);line=torch.tensor([1,1,1,1,1,0,0,2,2])
    mask=targets(idx,line,1)
    assert mask.nonzero().flatten().tolist()==[2,3]and not targets(idx,line,2).any()
    x=torch.arange(1.,28.).view(3,9).requires_grad_()
    groups=[torch.arange(9)%3==j for j in range(3)]
    y=[torch.stack(direct(*x,groups,mask,a))for a in ARMS]
    assert torch.equal(*y)
    grads=[torch.autograd.grad(t.sum(),x)[0]for t in y]
    assert torch.equal(*grads)and grads[0].min()>0
    print("PLAYROOM",TEST,"held contrasts, full answer supervision and exact question exchange")


if __name__=="__main__":run()
