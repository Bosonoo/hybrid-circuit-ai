"""Seed 2 writer only. Verify a real active prefix as well as the fully reset chunk."""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorship_fit as fit


def checked(net,base,stream):
    x,_=fit.piece(stream,1)
    assert net.condition=="writer"
    contact=(x[:,:-1]==2)&(x[:,1:]>=8)
    row,j=contact.nonzero()[0].tolist()
    length=j+2
    assert x[row,length-2]==2 and x[row,length-1]>=8
    for line in x.tolist():
        last=len(line)-line[::-1].index(0)-1
        assert 2 not in line[last:]
    before=fit.checksum(net)
    cpu=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state()
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        for span in (x.shape[1],length):
            given=x[:,:span].contiguous()
            old,a=base(given)
            y,b=net(given)
            assert torch.equal(old,y) and torch.isfinite(y).all()
            assert len(a)+1==len(b)
            assert all(torch.equal(p,q) for s,t in zip(a,b[:-1],strict=True)
                       for p,q in zip(s,t,strict=True))
            nonzero=b[-1][0].count_nonzero().item()
            if span==x.shape[1]:
                assert nonzero==0
            else:
                assert b[-1][0][row].count_nonzero().item()>0
    assert fit.checksum(net)==before
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    return x.numel(),dict(full=x.numel(),empty=0,length=length,row=row,active=nonzero,
        prefix=given.numel(),opportunities=int(contact.sum()),weights=before,unchanged=1,
        source=fit.digest(Path(__file__)),loop=fit.digest(Path(fit.__file__)))


def run(h,a,phase,attempt):
    slot=fit.folder(h,a,2,"writer","home")/(phase+str(attempt))
    original=fit.agree
    def verify(net,base,stream):
        n,proof=checked(net,base,stream)
        fit.store(slot/"prefix.json",proof)
        print("prefix",proof["length"],proof["active"],proof["empty"],flush=True)
        return n
    # Process-local diagnostic hook. The original fit and state update stay unchanged.
    fit.agree=verify
    try:
        fit.run(h,a,2,"writer",phase,attempt)
    finally:
        fit.agree=original
    assert (slot/"prefix.json").exists()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=fit.PARENTS)
    cli.add_argument("phase",choices=("pre","fit"))
    cli.add_argument("--attempt",type=int,required=True)
    run(**vars(cli.parse_args()))
