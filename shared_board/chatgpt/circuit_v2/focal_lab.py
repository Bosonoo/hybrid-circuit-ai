"""Practice on random light and a printed mark. No text label is fitted."""
import torch
import torch.nn.functional as F
from focal import bins,WIDTHS,TAPS
from pane_field import unit


PRACTICE=16611897
MEASURE=16631903
COUNT=1024
L2=.0001


def solve(line,k):
    u=F.interpolate(line[:,None].double(),size=k*8,mode="linear",align_corners=False)[:,0]
    x=u[:,bins(k)].transpose(0,1)
    y=line.double().T[:,:,None]
    gram=x.transpose(1,2) @ x+L2*torch.eye(TAPS,dtype=torch.float64)
    coeff=torch.linalg.solve(gram,x.transpose(1,2) @ y).squeeze(-1)
    coeff=coeff/coeff.sum(1,keepdim=True)
    return coeff.float(),float(((x*coeff[:,None]).sum(2)-line.T).square().mean().sqrt())


def response(printed,marker,k):
    expected=F.interpolate(marker,size=(k,k),mode="nearest")
    return (unit(printed)*unit(expected)).sum((-2,-1)).abs().flatten()


def scale(g,marker,k):
    # The registered mark touches the top of the sheet. Other borders
    # are illuminated, outside the ink. Vary the surrounding lights.
    images=torch.rand((COUNT,1,20,24),generator=g)
    glyph=(marker>0).float()
    images[:,:,:16,4:20]=glyph
    light=.14*torch.rand((COUNT,1,1,1),generator=g)
    gain=.35+.45*torch.rand((COUNT,1,1,1),generator=g)
    page=light+images*gain
    page[::2]=1.-page[::2]
    corr=[]
    for method in ("nearest","bilinear"):
        full=F.interpolate(page,scale_factor=k/16.,mode=method,
                 align_corners=None if method=="nearest" else False)
        tile=full[:,:,:k,k//4:k//4+k]
        corr.append(response(tile,marker,k).mean())
    return torch.stack(corr)


def fit(seed,marker):
    g=torch.Generator().manual_seed(PRACTICE+seed)
    light=torch.rand(COUNT,128,generator=g)
    kernels=[]
    levels=[]
    errors=[]
    for k in WIDTHS:
        c,rms=solve(light,k)
        kernels.append(c)
        errors.append(rms)
        q=scale(g,marker,k)
        assert q[0]>q[1]
        levels.append(q)
    return torch.stack(kernels),torch.stack(levels),errors
