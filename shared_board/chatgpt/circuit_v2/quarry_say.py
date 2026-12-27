"""QUARRY. The same agent as BOOKCLOTH. Only the depth of its subject inlet varies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import bobbin_cell as cell
from seafold_read import Clock,pack
from bookcloth_say import Talk as Author
from quarry_teach import voltage


class Pulse(Clock):
    def __init__(self,model,depth):
        self.depth=depth
        self.current=torch.zeros(12,1,640,device="cuda")
        self.v=torch.zeros(12,640,device="cuda")
        super().__init__(model,"cuda")
        assert self.buf.shape==(12,28197)

    def step(self):
        start=0
        values=[]
        for group in self.layout:
            row=[]
            for n in group:
                row.append(self.buf[:,start:start+n].contiguous())
                start+=n
            values.append(tuple(row))
        assert start==self.buf.size(1)
        out,tail,v=voltage(self.net,self.x,self.current,self.depth,tuple(values))
        self.v.copy_(v[:,0])
        return torch.cat((out[:,0],pack(tail)),dim=1)


class Talk(Author):
    def __init__(self,net,lex,s,arm,depth):
        self.net=net
        self.lex=lex
        self.surface=s
        self.allowed=torch.tensor(lex.legal,device="cuda",dtype=torch.bool)
        assert self.allowed.shape==(4096,)and self.allowed[3]and not self.allowed[:3].any()
        assert arm in cell.ARMS
        self.arm=arm
        self.clock=Pulse(net.writer,depth)
        # Check the exposed voltage survives capture and updates on replay.
        self.clock.x[:,0]=1
        self.clock.buf.copy_(pack(self.clock.init))
        expected=net.writer(self.clock.x,self.clock.init)
        r=voltage(net.writer,self.clock.x,self.clock.current,depth,self.clock.init)
        z=self.clock.one()
        assert torch.equal(z,torch.cat((expected[0][:,0],pack(expected[1])),1))
        assert torch.equal(self.clock.v,r[2][:,0])

        self.clock.current.fill_(.125)
        test=voltage(net.writer,self.clock.x,self.clock.current,depth,self.clock.init)
        assert not torch.equal(test[0],r[0])
        assert torch.equal(self.clock.one(),torch.cat((test[0][:,0],pack(test[1])),1))
        assert torch.equal(self.clock.v,test[2][:,0])
        self.clock.current.zero_()
