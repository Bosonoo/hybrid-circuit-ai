"""Accuracy checks for the local recurrent scan. No user files required."""
import unittest
from pathlib import Path
import argparse
import json
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_scan import serial
from hinge_kernel import native
from book_train import store,digest


def verify(device):
    out=[]
    for k in [1,2,3]:
        torch.manual_seed(396223+k)
        for n,t,d in ((1,1,1),(3,17,67),(4,256,512),(2,97,6144)):
            inputs=[]
            for i in range(3):
                shape=(n,t,d) if i<2 else (n,d)
                x=torch.rand(*shape,device=device)
                if i==0:
                    x[:,::13,::5]=0.
                    x[:,::7,1::5]=1.
                else:
                    x=x*2.-1.
                inputs.append(x.requires_grad_(True))
            e=torch.randn(n,d,t,device=device).transpose(1,2)
            def result(fn):
                y=fn(*inputs)
                g=torch.autograd.grad(y,inputs,grad_outputs=e)
                return (y,*g)
            a,b=result(serial),result(native)
            drift=[(u-v).abs().max().item() for u,v in zip(a,b,strict=True)]
            assert all(torch.isfinite(v).all() for v in (*a,*b))
            out.append(dict(seed=k,batch=n,ticks=t,cells=d,forward=drift[0],decay=drift[1],
                            stimulus=drift[2],initial=drift[3]))
            assert max(drift)==0.,out[-1]
    return out


def run(path):
    assert torch.cuda.is_available()
    folder=path/"v2hingelocalr"
    folder.mkdir(exist_ok=True)
    meta=dict(code=digest(Path(__file__).with_name("hinge_kernel.py")),
              test=digest(Path(__file__)),rows=verify("cuda"))
    p=folder/"gradients.json"
    if not p.exists():
        store(p,meta)
    assert json.loads(p.read_bytes())==meta
    print("CUDA sequences checked",len(meta["rows"]))


class RecurrenceTest(unittest.TestCase):
    def test_cpu_reference_routes(self):
        self.assertEqual(len(verify("cpu")),12)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    run(cli.parse_args().root)
