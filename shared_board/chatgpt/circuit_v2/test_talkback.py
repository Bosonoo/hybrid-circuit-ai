"""TALKBACK. Bound the learned current and keep the original when another decision wins."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import talkback_run as lab
from talkback_cell import torch,LINKS,POWER,strength,change,connect,ARMS


def test():
    lab.setup()
    torch.manual_seed(401813)
    logits=torch.tensor([[0.,0.,0.,0.],[-99.,100.,-99.,-99.],[0.,1.,2.,-1.],
                         [0.,1.,-1.,-1.],[1.,0.,-1.,-1.],[0.,1.,0.,1.]])
    line=torch.eye(17)[list(LINKS)]
    a=strength(logits)
    assert a.shape==(6,1)and a[1]==1 and 0<a[3]<1
    assert not a[[0,2,4,5]].any()
    prior=torch.randn(6,17).tanh()*POWER
    after=change(prior,line,a)
    assert torch.equal(prior[[0,2,4,5]],after[[0,2,4,5]])
    assert torch.equal(after[1],POWER*line[0])and torch.isfinite(after).all()
    assert connect(prior,None,None,None,None,"off")[0]is prior
    # An added current can lose to stronger language evidence.
    competing=torch.zeros(17)
    competing[0]=25.
    assert (competing+after[1]).argmax()==0
    assert len(set(ARMS))==6
    docs=[]
    for i in (1,2,3):
        t=lab.trials(i)
        assert len(t)==24 and all(len(r["probes"])==10 for r in t)
        docs.append(lab.pin(t))
    print("TALKBACK electrodes, competition, ten branches and repeated histories",docs)


if __name__=="__main__":test()
