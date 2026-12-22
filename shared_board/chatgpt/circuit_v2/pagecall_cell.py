"""PAGECALL. Fit the expected value of looking. No display, target or trial index in the read decision."""
import torch

MODES=("original","always","weak","energy","blind","joint","sham")
PENALTY=.10
RIDGE=1.


def contacts(p,spelling):
    # The first output letter is six signed currents. At deployment the input
    # to this function is the model's actual read, never the intended letter.
    assert p.shape[-1]==6 and len(spelling)==len(p)
    mix=spelling[:,:6].double().abs()
    e=mix.mean(-1,keepdim=True)
    energy=torch.cat((e,e.square(),mix.amin(1,keepdim=True),mix.amax(1,keepdim=True)),1)
    route=p.double()
    blind=torch.cat((route,route.square().sum(1,keepdim=True),
                -(route*route.clamp_min(1.e-15).log()).sum(1,keepdim=True)),1)
    joint=torch.cat((blind,energy,blind*e),1)
    return dict(energy=energy,blind=blind,joint=joint,sham=joint)


def calibrate(x,y):
    assert x.ndim==2 and y.shape==(len(x),)
    # Same regularisation for every learned comparison. Fit an unpenalised intercept.
    x=x.double()
    y=y.double()-PENALTY
    centre=x.mean(0)
    scale=x.std(0,unbiased=False).clamp_min(1e-5)
    z=(x-centre)/scale
    fit=torch.linalg.solve(z.T@z+RIDGE*torch.eye(z.size(1),dtype=z.dtype),z.T@(y-y.mean()))/scale
    w=torch.cat((fit,(y.mean()-centre@fit).view(1)))
    assert torch.isfinite(w).all()
    return w


def request(p,spelling,weights,mode):
    assert mode in MODES
    active=torch.cat((p[:,:2],p[:,2:].sum(1,keepdim=True)),1).argmax(1)==2
    if mode=="original":
        return torch.zeros_like(active)
    if mode=="always":
        return active
    inputs=contacts(p,spelling)
    if mode=="weak":
        return active & (inputs["energy"][:,0]<.5)
    w=weights[mode]
    return active & ((inputs[mode]@w[:-1]+w[-1])>0.)
