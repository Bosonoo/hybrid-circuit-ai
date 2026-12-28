"""LONGKEEL. Independently verify sizes, layer ranges, dose and earlier gradients."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import longkeel_train as fit
import longkeel_counts as counts
import longkeel_read as scorer
import playroom_train as practice
from book_cell import Contacts
from longkeel_train import torch,teach,DEPTH,TOTAL,TRAIN


def run():
    torch.set_num_threads(1)
    torch.manual_seed(918)
    assert TRAIN==4734929 and practice.STEPS==640
    assert tuple(DEPTH)==counts.ARMS and counts.ALL==scorer.ALL
    assert teach.RATES==(*practice.teach.RATE,1.e-5)
    z=Contacts(640,12,False)
    width=sum(p.numel()for p in z.parameters())
    assert width==4097280
    for i in (1,2,3):
        for a in DEPTH:
            assert fit.proof(i,a)==practice.proof(i,"aligned")!=practice.proof(i,"mixed")
    # Miniature circuit, same contact recurrence, no data access.
    for a,length in DEPTH.items():
        assert TOTAL[a]==TRAIN+(length-1)*width
        stack=torch.nn.ModuleList(Contacts(16,12,False)for _ in range(12)).requires_grad_(False)
        x=torch.randn(2,11,16)
        def output():
            y=x
            for layer in stack:
                v=x.new_zeros(2,16)
                y,_=layer(y,(v,v),x.new_zeros(2,11,1,dtype=torch.bool))
            return y
        baseline=output()
        stack[-1].requires_grad_(True)
        part=torch.nn.ModuleDict(dict(tail=stack[-1]))
        lower=torch.nn.ModuleList(list(stack)[-length:-1]).requires_grad_(True)
        part.add_module("lower",lower)
        fixed=fit.wire.flat(stack,part)
        assert len(lower)==length-1 and len(set(map(id,part.parameters())))==6*length
        after=output()
        assert torch.equal(baseline,after)
        after[:,-1].square().mean().backward()
        for j,unit in enumerate(stack):
            for p in unit.parameters():
                assert (p.grad is not None)==(j>=12-length)
                if p.grad is not None:assert p.grad.norm()>0 and p.grad.isfinite().all()
        with torch.no_grad():
            for p in part.parameters():p.add_(p.grad,alpha=-.0001)
        assert fixed==fit.wire.flat(stack,part)and not torch.equal(after,output())
        print("LONGKEEL",a,TOTAL[a],"active, layers",13-length,"through 12, equality and delayed gradients")


if __name__=="__main__":run()
