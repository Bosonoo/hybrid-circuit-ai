"""WORDCURRENT. The added voltage is blind to labels, changes no spelling features."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wordcurrent_cell import task,Reader,check_initial,observe,body,act,prior,identity


def test():
    prior.old.old.configure()
    print(task.design(),len(task.practice_words()))
    for kind in ("circuit","gru"):
        torch.manual_seed(218)
        parent=body.Cell(kind)
        rows=task.scenarios("window")[:12]
        nets=[Reader(parent,v) for v in task.PROTOCOL]
        assert len({check_initial(net,parent) for net in nets})==1
        assert nets[2].add.shape==nets[3].add.shape
        for net in nets[2:]:
            x,v=observe(["Use this name.",""," ".join(task.NAMES[:4]),"Use this name.",
                         "Name use this.","This name use."])
            y=parent.sense(x)
            assert torch.equal(y[0],net.sense(x)[0])
            with torch.no_grad():
                net.add.uniform_(-.01,.01)
            extra=net.current(x)
            assert torch.equal(extra[0],extra[3]) and torch.equal(extra[0],extra[4])
            assert torch.equal(extra[0],extra[5]) and extra[0].abs().sum()>0
            assert extra[1:3].abs().sum()==0
            assert torch.equal(y[1],net.sense(x)[1])
            assert torch.equal(parent.inspect(x,v),net.inspect(x,v))
            normal=act(net,rows,"window","normal")
            altered=[task.replace(t,target=t.target[::-1],shown="Bogus",twin="Other") for t in rows]
            forged=act(net,altered,"window","normal")
            assert normal[:2]==forged[:2] and all(torch.equal(u,v) for u,v in zip(normal[2:],forged[2:]))
            swap=act(net,rows,"window","swap_query")
            assert normal[:2]==swap[:2] and not torch.equal(normal[2],swap[2])
            no=act(net,rows,"window","bypass")
            x=act(nets[0],rows,"window","normal")
            assert x[:2]==no[:2] and torch.equal(x[2],no[2]) and torch.equal(x[3],no[3])
    b,m=next(task.episodes(1))
    assert len(b)==32 and m.sum()==16
    assert all(x.questions==y.questions and x.target[1]!=y.target[1] for x,y in zip(b[::2],b[1::2]))
    print("Both families at parity. Targets and file contents withheld. No added word signal on silence.")


if __name__=="__main__":
    test()
