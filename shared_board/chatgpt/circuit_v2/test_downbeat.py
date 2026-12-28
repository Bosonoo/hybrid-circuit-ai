"""DOWNBEAT and SPAREKEYLIVE. CPU tests without a checkpoint, label or external action."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import downbeat_run as d
import sparekey_live as s
from downbeat_run import torch,POWER


def test_compete():
    p=torch.eye(5)
    r=torch.ones(5,1)
    a=d.delta(p,r,"symmetric")
    assert torch.equal(a[:,0],POWER*p[:,0])
    assert d.delta(p,r,"confidence").eq(POWER).all()
    p=torch.randn(1024,5).softmax(1)
    r=torch.rand(1024,1)
    assert d.delta(p,r*0,"symmetric").eq(0).all()
    assert d.delta(p,r,"none").eq(0).all()
    t=d.delta(p,r,"symmetric")
    q=d.delta(p,r,"confidence")
    assert torch.equal(t,torch.where(p.argmax(1,True)==0,q,q*0.))
    assert 0<=t.min()and t.max()<=POWER and q.min()>=0 and q.max()<=POWER
    assert not d.delta(torch.ones(3,5)/5,torch.ones(3,1),"confidence").any()


def test_local():
    from switchplate_cell import Contact,FEATURE,ADDR
    import threader_cell
    m=threader_cell.Gate("rc")
    a=Contact()
    x=torch.randn(10,17,FEATURE)
    valid=torch.arange(17)[None]<torch.arange(8,18)[:,None]
    v=torch.randn(10,17,256)
    raw=(x,v,valid)
    route,start,posts,sites,focus=a(raw)
    read,keep=a.levels(route)
    _,_,bias,obs=m.current(raw,v[:,:,:ADDR],torch.zeros(10,ADDR),torch.zeros(10,ADDR))
    assert not bias[:,0].any()and bias.shape==(10,17)
    assert not d.delta(obs[0],read,"symmetric").any()
    assert not read.any()and not keep.any()
    assert d.ALL==("symmetric","confidence")and s.RULE=="last_apart"
    assert len(d.code())>=2 and len(s.code())>=2


if __name__=="__main__":
    s.reader.fit.setup()
    test_compete()
    test_local()
    print("DOWNBEAT competition and live interfaces verified")
