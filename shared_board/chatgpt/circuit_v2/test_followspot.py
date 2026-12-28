"""FOLLOWSPOT. Check uniform reconstruction, prefix causality and separation of labels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import followspot_current as f
from followspot_current import torch
from firstbar_cases import deck,Lexicon


@torch.no_grad()
def test():
    torch.manual_seed(86612)
    app=f.run.m.Filter()
    x=torch.randn(16,43,128).tanh()
    mask=torch.arange(43).unsqueeze(0)<40-torch.arange(16).unsqueeze(1)
    uniform,active=f.values(app,x,mask)
    prior=torch.zeros_like(uniform)
    for j in range(x.size(1)):
        prior=torch.where(mask[:,j,None],(63./64)*prior+x[:,j]/64,prior)
    assert torch.allclose(uniform,prior,rtol=0.,atol=1.e-7)
    assert (active!=uniform).any()
    other=x.clone()
    other[~mask]=4.
    replay=f.values(app,other,mask)
    assert torch.equal(active,replay[1])and torch.equal(uniform,replay[0])
    m=torch.zeros_like(mask)
    m[:,:11]=True
    base=x.clone()
    base[:,11:]=0.
    assert torch.equal(f.values(app,x,m)[1],f.values(app,base,m)[1])
    none=torch.zeros_like(active)
    assert torch.equal(f.adjusted(none,active),none)
    assert torch.allclose(f.adjusted(active,uniform).norm(dim=1),uniform.norm(dim=1))
    sample=dict(native=prior,uniform=uniform,select=active,equal=active,label=prior)
    b=f.currents(sample,{k:v.flip(0)for k,v in sample.items()})
    assert torch.equal(b["donor"],active.flip(0))and torch.equal(b["other"],prior.flip(0))
    print("FOLLOWSPOT alternative current checks",flush=True)


def verify(home):
    q=[r[2][n][0]for r in deck()for n in range(8)]
    assert len(q)==192
    for i in range(1,4):
        lex=Lexicon(home,i)
        seen=f.encoded(lex,q,"cpu")
        assert f.labels(lex,q,seen).any(1).all()
        m,info=f.reader(home,i)
        assert not any(p.requires_grad for p in m.parameters())
        print("FOLLOWSPOT",i,info["model"][:12],flush=True)


if __name__=="__main__":
    test()
    if len(sys.argv)==2:verify(Path(sys.argv[1]))
