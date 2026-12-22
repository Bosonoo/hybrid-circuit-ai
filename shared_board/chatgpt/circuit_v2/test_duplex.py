"""DUPLEX. No data download or inherited network needed."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duplex_run as r
from duplex_run import c,cell


def check():
    torch.set_num_threads(1)
    assert c.check()==r.LOCK
    sizes=[]
    for i in (1,2,3):
        s=r.schedule(i)
        assert len(s)==768 and not (s[:,::2]+1-s[:,1::2]).ne(0).any()
    for kind in c.READERS:
        net=r.fresh(kind,1)
        sizes.append(cell.units(net))
        assert abs(sizes[-1]-15956)<230
        x=torch.randn(4,32,72)
        x[:,:,-1]=1.
        a=cell.Sheet(x,torch.randint(8,4096,(4,32,10)))
        b=cell.Sheet(-x,torch.randint(8,4096,(4,32,10)))
        b.x[:,:,-1]=1.
        sign=torch.ones(4)
        positive=net.load_pair([a,b],sign)
        swapped=net.load_pair([b,a],-sign)
        assert torch.equal(positive,swapped.roll(16,1))
        single=net.update(net.initial(4),a,0,sign)
        assert not single[:,16:].ne(0).any()
        assert torch.equal(single[:,:16],positive[:,:16])
        assert torch.equal(net.update(positive,b,1,sign),positive)
        question=x[:,None].repeat(1,6,1,1)
        q=net.hear(positive,question)
        t=net.hear(swapped,question)
        assert torch.allclose(q.value,t.value,atol=2e-6,rtol=0)
        y=torch.zeros(4,6,10,dtype=torch.long)
        y[:,:,0]=torch.arange(8,14)
        y[:,:,1]=3
        val=net.alphabet[y.flatten(0,1)]
        hit,wrong,tie=cell.outcome(net,q._replace(value=val),y)
        assert hit.all() and not wrong.any() and not tie.any()
        assert cell.outcome(net,q._replace(value=val*0.),y)[2].all()
        val[:,1]=net.alphabet[22]
        assert not cell.outcome(net,q._replace(value=val),y)[0].any()
        cell.cost(net,q,y).backward()
        assert float(net.receive.weight.grad.abs().sum())>0
    print("DUPLEX",sizes,r.LOCK,"exchange, hold, exact stop, parity and gradient OK")


if __name__=="__main__":
    check()
