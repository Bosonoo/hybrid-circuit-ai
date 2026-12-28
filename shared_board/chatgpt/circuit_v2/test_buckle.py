"""BUCKLE. Independent direct stepping, causal input, reset, chunk and silence tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import buckle_cell as k
from buckle_cell import torch


def close(x,y):
    torch.testing.assert_close(x,y,atol=4.e-6,rtol=0.)


@torch.no_grad()
def test_recurrence():
    torch.manual_seed(29171)
    torch.set_num_threads(1)
    x=torch.randn(7,96,128)
    live=torch.rand(7,96)<.85
    live[:,25:39]=False
    clear=torch.rand_like(live.float())<.04
    for name in k.MODES:
        cell=k.Pulse(name)
        start=torch.randn(7,8)
        assert cell(x,live,start)[0].abs().max()==0
        cell.last.weight.uniform_(-1.,1.)
        for blanks in (None,clear):
            out,whole=cell(x,live,start,blanks)
            f,s=start.chunk(2,1)
            for j in range(96):
                if blanks is not None:
                    f=f.masked_fill(blanks[:,j:j+1],0.)
                    s=s.masked_fill(blanks[:,j:j+1],0.)
                a,b=cell.first(x[:,j]).tanh().chunk(2,1)
                p={"now":a*b,"bind":f*b,"sum":(f+b)/2}[name]
                f=torch.where(live[:,j:j+1],.65*f+.35*a,f)
                s=torch.where(live[:,j:j+1],.96*s+p,s)
                close(whole[:,j],torch.cat((f,s),1))
                close(out[:,j],cell.last(s))
            state=start
            for l,r in ((0,23),(23,39),(39,41),(41,85),(85,96)):
                y,z=cell(x[:,l:r],live[:,l:r],state,None if blanks is None else blanks[:,l:r])
                close(out[:,l:r],y)
                close(whole[:,l:r],z)
                state=z[:,-1]
            poison=x.clone()
            poison[:,42:]+=100.
            poison[~live]=-111.
            y,z=cell(poison,live,start,blanks)
            close(out[:,:42],y[:,:42])
            close(whole[:,:42],z[:,:42])
    print("BUCKLE causal steps, silence, reset, chunk parity OK")


if __name__=="__main__":test_recurrence()
