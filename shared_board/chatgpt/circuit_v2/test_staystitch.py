"""Unit, equality and leakage tests for temporary routing supervision."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlampr_fit as old
import staystitch_fit as fit
from staystitch_fit import c,m,torch,lessons,read,ARMS,digest
from twinlamp_audit import check

from staystitch_loss import deposits
import staystitch_cases as follow


def stability():
    gen=torch.Generator().manual_seed(831)
    raw=torch.randn(2,9,4,dtype=torch.float64,generator=gen)
    y=torch.tensor([[0,1,1,0,2,2,2,0,0],[2,2,0,1,1,0,0,0,0]])
    heard=torch.tensor([[1]*8+[0],[1]*7+[0,0]]).bool()
    which=torch.tensor([True,False])
    on=torch.tensor([True,True])
    scores=deposits(raw,y,heard,which,on)
    truth=[0.]*4
    for i in range(2):
        u=raw[i].sigmoid()
        for k in (1,2):
            ids=torch.where(y[i]==k)[0]
            dest=(k==1)!=bool(which[i])
            side=1-u[ids,1]if dest else u[ids,1]
            col=2+int(dest)
            truth[0]+=(-torch.log(side*u[ids,0])).mean()/4.
            for j in ids:
                end=int(torch.where(y[i]>0)[0][-1])+1
                last=int(heard[i].sum())
                truth[1]+=-torch.log(u[j+1:end,col].prod())/(4*len(ids))
                truth[2]+=-torch.log(u[j+1:last,col].prod())/(4*len(ids))
                truth[3]+=-torch.log(u[j+1:last,2:].prod())/(8*len(ids))
    assert max(abs(a-b)for a,b in zip(scores,truth))<1.e-9
    raw[~heard]=78.
    assert all(torch.equal(a,b)for a,b in zip(scores,deposits(raw,y,heard,which,on)))
    raw=raw.float()
    raw[:,:,1]=32.
    raw[:,:,2]=-44.
    assert (1.-raw[:,:,1].sigmoid()).eq(0).all()
    raw.requires_grad_(True)
    a,b,_,_=deposits(raw,y,heard,which,on)
    (a+b).backward()
    assert raw.grad.isfinite().all()and raw.grad[0,4,1]>.05 and raw.grad[0,4,2]<-.05
    assert raw.grad[~heard].abs().sum()==0.


def branches(lex):
    questions=follow.deck()
    (x,y),sig=fit.pack(lex,[v[2:]for v in questions])
    assert all(set(x[j].tolist())!={0} for j in range(len(x)))
    assert not y[2::3].any()and (y[::3]==1).any(1).all()and (y[1::3]==1).any(1).all()
    print("revisions",len(x),int((x>=8).sum(1).max()),c.pin(questions),sig,flush=True)


def test(h,out):
    check()
    stability()
    lex,pool,info=fit.surface(h,out,1)
    branches(lex)
    for i in (1,2,3):
        q=c.curriculum(i)
        slots,keys=fit.pack(lex,q)
        guide=lessons(i,q,slots[1])
        label=slots[1].clone()
        assert torch.equal(guide,lessons(i,q,label))
        assert torch.equal(label,slots[1])
        assert not guide[:4096,:2].any()
        for j in range(4096,len(q)):
            p,y,n=q[j]
            assert not y or bool(guide[j,2])==(p.index(y)<p.index(n))
    q=c.curriculum(1)
    slots,keys=fit.pack(lex,q)
    guide=lessons(1,q,slots[1])
    model,opt=fit.init(1)
    data=read(old.folder(h,1,"guide")/"pre.json")
    assert digest(model.state_dict())==data["cfg"]["first"]
    assert data["cfg"]["input"]==info
    for j,b in enumerate(c.batches(1)):
        if j==110:break
        now=fit.update(model,opt,(*slots,guide),pool,b,"guide",j+1)
        assert all(now[k]==v for k,v in data["history"][j].items())
    x=pool[slots[0][4096:4100]]
    present=slots[0][4096:4100]>=8
    expected=m.inspect(model,x,present,"split")
    for mode in ARMS:
        loss,weight,terms=fit.objective(model,x,present,slots[1][4096:4100],guide[4096:4100],mode)
        assert loss.isfinite()
        observed=m.inspect(model,x,present,"split")
        assert all(torch.equal(a,b)for a,b in zip(observed,expected,strict=True))
        assert torch.equal(m.weight(m.expanded(*expected[2:4]),expected[-1]),weight)
    print("STAYSTITCH 3 x 384 audited, 110 Guide updates matched, 4 training observers removed")


if __name__=="__main__":
    fit.ready()
    test(Path(sys.argv[1]),Path(sys.argv[2]))
