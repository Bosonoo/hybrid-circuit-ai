"""Unit, equality and leakage tests for temporary routing supervision."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlamp_fit as old
import twinlampr_fit as fit
from twinlampr_fit import c,m,torch,lessons,read,ARMS,digest
from twinlamp_audit import check


def test(h,out):
    check()
    lex,pool,info=fit.surface(h,out,1)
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
    data=read(old.folder(h,1,"split")/"pre.json")
    assert digest(model.state_dict())==data["cfg"]["first"]
    assert data["cfg"]["input"]==info
    for j,b in enumerate(c.batches(1)):
        if j==110:break
        now=fit.update(model,opt,(*slots,guide),pool,b,"zero",j+1)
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
    print("TWINLAMPR 3 x 384 audited, 110 Split updates matched, 4 training observers removed")


if __name__=="__main__":
    fit.ready()
    test(Path(sys.argv[1]),Path(sys.argv[2]))
