"""Transport must preserve complete numerical state without an unpickler."""
import tempfile
import unittest
from pathlib import Path
import torch
from book_store import export,restore,inspect,signature,unpack


def same(a,b):
    if isinstance(a,torch.Tensor):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    elif isinstance(a,dict):
        if list(a)!=list(b):
            raise AssertionError("keys")
        for k in a:
            same(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        if type(a) is not type(b):
            raise AssertionError("type")
        for x,y in zip(a,b,strict=True):
            same(x,y)
    elif not (type(a) is type(b) and a==b):
        raise AssertionError("value")


class TestStore(unittest.TestCase):
    def test_export(self):
        torch.manual_seed(131)
        net=torch.nn.Linear(4,3)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        x=torch.randn(8,4)
        def step(net,opt):
            opt.zero_grad()
            v=net(x)
            v.abs().mean().backward()
            opt.step()
            return v.detach()
        step(net,opt)
        state=dict(model=net.state_dict(),opt=opt.state_dict(),hash="7"*64,step=100,
                   best=1.,unimproved=0,live=((x,x[:,2]),(x[:,:1],x.bfloat16())),
                   cpu_rng=torch.get_rng_state(),gpu_rng=None)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            old,new,plain=root/"old.pt",root/"new.pt",root/"numbers.v2r"
            torch.save(state,old)
            initial=signature(old)
            m=export(old,plain,initial)
            self.assertEqual(m["step"],100)
            self.assertEqual(inspect(plain,m["sha256"],initial),m)
            restore(plain,new,m["sha256"],initial)
            read=torch.load(new,weights_only=True)
            same(read,state)
            other=torch.nn.Linear(4,3)
            other.load_state_dict(read["model"],strict=True)
            teacher=torch.optim.AdamW(other.parameters())
            teacher.load_state_dict(read["opt"])
            for _ in range(10):
                self.assertTrue(torch.equal(step(net,opt),step(other,teacher)))
            torch.testing.assert_close(net.state_dict(),other.state_dict(),rtol=0,atol=0)
            self.assertRaises(ValueError,unpack,plain,m["sha256"],"a"*64)
            self.assertRaises(ValueError,unpack,plain,"0"*64,initial)
            with plain.open("ab") as f:
                f.write(b"x")
            self.assertRaises(ValueError,unpack,plain,signature(plain),initial)
