"""TEMPER. Train through the bounded REDRESS intervention in the ordinary writer.

The rolling association, read ports, all gates and original weights stay in situ.
Only this model instance receives the intervention. No history or external answer.
"""
import math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from types import MethodType
import torch

from book_pledge import speakers
from book_rivet import Rivet,norm
from redress_cell import update,reference


CHOICES = ("attenuated","corrected")


def apply(module,rule,step=update):
    assert isinstance(module,Rivet) and module.retain
    assert (module.rows,module.width)==(32,192) and not getattr(module,"silent",False)
    assert rule in CHOICES or rule=="original"
    assert step in (update,reference)
    assert module.deposit.__func__ is Rivet.deposit

    def write(self,drive,old,stim,tokens,bank):
        prev,owner = bank
        user = speakers(tokens,owner)
        k = torch.tanh(self.contacts(torch.cat((old[:,None],drive[:,:-1]),1)).float())
        trigger = torch.tanh(self.contacts(drive).float())
        rate = torch.sigmoid(self.rate(drive).float()+self.slow)
        aligned = self.embedding(self.related[tokens])[...,:self.width]*math.sqrt(self.d)
        value = torch.tanh(.66*norm(stim[...,:self.width]+aligned))
        allow = (user>0)&(tokens>=8)
        # The writer may be under bfloat16 autocast. Keep the 32x32 composition
        # and the 32x192 memory at full precision, including silent holds.
        with torch.autocast(device_type=drive.device.type,enabled=False):
            M = step(prev.view(len(tokens),32,192),k,rate,value.float(),allow,tokens.eq(0),rule)
        memory = M.flatten(2)
        return memory,trigger,(memory[:,-1].contiguous(),user[:,-1:].contiguous())

    module.deposit = MethodType(write,module)


def exercise():
    """Compare with the original diagonal and both direct time-step recurrences."""
    torch.set_num_threads(1)
    torch.manual_seed(181233)
    net = Rivet("small",False)
    net0 = net.state_dict()
    x = torch.tensor([[1,101,24,2,83,4,1,20,0,1,77,10,3],
                      [73,7,11,41,68,0,37,54,1,27,8,48,70]])
    n,T = x.shape
    d = net.d
    prior = torch.rand(n,6144).mul_(2).sub_(1).requires_grad_(True)
    owner = torch.tensor([[0.],[1.]])
    a = torch.randn(n,T,d,requires_grad=True)
    b = torch.randn(n,d,requires_grad=True)
    s = torch.randn(n,T,d,requires_grad=True)
    vars0 = [prior,a,b,s,net.contacts.weight,net.rate.weight,net.slow,net.embedding.weight]
    test = torch.randn(n,T,6144)
    def calc():
        m,k,t = net.deposit(a,b,s,x,(prior,owner))
        assert m.abs().max()<=1.000001
        assert torch.equal(m[:,-1],t[0]) and not m[x.eq(0)].count_nonzero()
        assert torch.equal(m[0,0],prior[0])
        # Parallel prefixes have different floating-point addition orders.
        torch.testing.assert_close(m[0,3:7],m[0,2].expand(4,-1),rtol=0,atol=1.e-6)
        assert torch.equal(m[1,6:9],torch.zeros_like(m[1,6:9]))
        assert not torch.equal(m[1,0],prior[1])
        g = torch.autograd.grad((m*test).sum()*.01+k.mean(),vars0)
        assert all(torch.isfinite(v).all() and v.count_nonzero() for v in g)
        return [m.detach(),k.detach(),t[1],*g]
    def match(u,v):
        for p,q in zip(u,v,strict=True):
            torch.testing.assert_close(p,q,rtol=8e-5,atol=4e-6)
        return max((p-q).abs().max().item() for p,q in zip(u,v,strict=True))
    baseline = calc()
    both = []
    for mode in ("original",*CHOICES):
        apply(net,mode)
        block = calc()
        if mode=="original":
            match(baseline,block)
        with torch.no_grad():
            carry = (prior,owner)
            steps = []
            for j in range(T):
                m,_,carry = net.deposit(a[:,j:j+1],b if j==0 else a[:,j-1],s[:,j:j+1],x[:,j:j+1],carry)
                if 3<=j<=6:
                    assert torch.equal(m[0],steps[2][0])
                steps.append(m)
            err = match([torch.cat(steps,1)],[block[0]])
        del net.deposit
        apply(net,mode,reference)
        grad = match(calc(),block)
        both.append(block[0])
        del net.deposit
        print(mode,"clock",err,"all",grad,flush=True)
    assert not torch.equal(both[0],both[1]) and not torch.equal(both[1],both[2])
    assert list(net.state_dict()) == list(net0)


if __name__ == "__main__":
    exercise()
