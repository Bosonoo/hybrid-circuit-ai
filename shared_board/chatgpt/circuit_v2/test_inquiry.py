"""Independence checks on template ordering, mask, shuffle, and unchanged memory."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inquiry_run as r


def main():
    torch.set_num_threads(1)
    assert r.task.lock()==r.LOCK
    for i in (1,2,3):
        rows,sel=r.order(i)
        assert torch.equal(rows.flatten().bincount(),torch.full((256,),16,dtype=torch.long))
        assert int(sel.min())==0 and int(sel.max())<len(list(r.task.practice()))
    x=torch.arange(24).view(4,6,1).float()
    mask=torch.arange(6)[None,:]<torch.tensor([0,1,3,6])[:,None]
    y=r.rotate(x,mask)
    assert torch.equal(x[~mask],y[~mask]) and torch.equal(x.sort(1).values,y.sort(1).values)
    assert (x!=y).sum()==9
    assert r.task.deck("new")[0]["page"]==r.task.deck("new")[1]["owner"]
    for kind in ("local","gru"):
        net=r.r.fresh(kind,2).eval().requires_grad_(False)
        bank=torch.randn(1,32,192)
        q=torch.randn(1,32,72)
        q[:,:,-1]=1.
        mem=bank.clone()
        a=net.attend(bank,q)
        _=net.attend(bank,-q)
        b=net.attend(bank,q)
        assert torch.equal(bank,mem) and all(torch.equal(x,y) for x,y in zip(a,b))
        assert sum(w.numel() for w in net.topic.parameters())==4640
    print("INQUIRY deck, ordering, role exchange, masks and bank passed")


if __name__=="__main__":
    main()
