"""Redress algebra and parity. Controlled examples only, no learned model."""
from pathlib import Path
import math,sys,csv,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from redress_cell import update,reference,operators
MODES=("original","attenuated","corrected")


def failure():
    # Put this two-row, one-value counterexample anywhere in a wider bank.
    m=torch.tensor([[.98],[-.98]],dtype=torch.float64)
    q=torch.full_like(m,2**-.5)
    a,g=.5,.98
    y=torch.tensor([[.95]],dtype=torch.float64)
    full=(g*torch.eye(2,dtype=q.dtype)-a*q@q.T)@m+a*q@y
    assert full[0,0]>1. and torch.allclose(q.T@m,torch.zeros((1,1),dtype=q.dtype))
    return float(full[0,0])


def inspect(i,length,width,mode):
    rows=32
    B=3
    def gen(*shape):
        return torch.rand(*shape,dtype=torch.float64)
    torch.manual_seed(i)
    initial=gen(B,rows,width)*2.-1.
    initial[0]=.999999*initial[0].sign()
    k=2*gen(B,length,rows)-1
    k[0,2:,1:]=0.
    k[2,4:7]=k[2,1:4].flip(0)
    k[1,2]=0.
    k[1,8]*=.001
    value=2*gen(B,length,width)-1.
    rate=gen(B,length,rows)
    owner=gen(B,length)>.2
    owner[:,0]=owner[:,-2:]=False
    owner[0,1:6]=True
    owner[1,1:10]=True
    reset=torch.zeros_like(owner)
    reset[1,length//2]=True
    reset[2,3]=True
    owner[reset]=False
    mask=(owner,reset)
    x=(initial,k,rate,value)
    for t in x:t.requires_grad_()
    ref=reference(*x,*mask,mode)
    actual=update(*x,*mask,mode)
    A,b=operators(k,rate,value,*mask,mode)
    worst=float((A.abs().sum(-1)+b.abs()).max().detach())
    assert worst<=1+1e-12
    assert torch.isfinite(actual).all()
    assert torch.all(actual[reset]==0.) and torch.equal(actual[:,0],initial)
    # Equal mathematically. Parallel association can change rounding.
    before=torch.cat((initial[:,None],actual[:,:-1]),dim=1)
    assert torch.allclose((actual-before)[~(owner|reset)],torch.zeros_like(actual[~(owner|reset)]),atol=1e-12)
    cost=gen(*ref.shape)-.5
    da=torch.autograd.grad((ref*cost).sum(),x)
    db=torch.autograd.grad((actual*cost).sum(),x)
    gap=max(float((u-v).abs().max())for u,v in zip(da,db,strict=True))
    err=float((ref-actual).abs().max().detach())
    limit=float(actual.abs().max().detach())
    assert max(err,gap)<=1.e-6 and limit<=1.
    # The same terminal must be reached from separate chunks.
    with torch.no_grad():
        j=length//2-3
        z=k,rate,value,owner,reset
        left=update(initial,*(a[:,:j]for a in z),mode)
        right=update(left[:,-1],*(a[:,j:]for a in z),mode)
        split=float((actual-torch.cat((left,right),1)).abs().max())
        assert split<=1.e-6
        if mode=="corrected":
            # A single addressed row leaves the original rule unchanged.
            one=k.clone()
            one[:,:,1:]=0.
            y=update(initial,one,rate,value,*mask,mode)
            v=update(initial,one,rate,value,*mask,"original")
            assert torch.allclose(y,v,rtol=1.e-12,atol=1.e-12)
    return dict(seed=i,rows=rows,width=width,length=length,mode=mode,histories=B,budget=worst,
               peak=limit,forward=err,gradient=gap,split=split,raw_example=failure())


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    results=[inspect(i,t,w,m)for i in (1,2,3)for t,w in ((17,1),(32,192),(65,192))for m in MODES]
    if sys.argv[1:]==["write"]:
        import report
        report.output("redress_algebra_001.csv",results)
    else:
        assert len(sys.argv)==1
        f=Path(__file__).with_name("metrics")/"redress_algebra_001.csv"
        with f.open(encoding="utf-8-sig",newline="")as h:records=list(csv.DictReader(h))
        assert len(records)==len(results)
        for x,y in zip(results,records,strict=True):
            assert set(x)==set(y)
            for k,v in x.items():
                if isinstance(v,float):assert abs(float(y[k])-v)<1e-10
                else:assert str(v)==y[k]
    print("REDRESS",len(results),"checks",[(k,max(x[k]for x in results))
          for k in ("peak","forward","gradient","split","raw_example")])
