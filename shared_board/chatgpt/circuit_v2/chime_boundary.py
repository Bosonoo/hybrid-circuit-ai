"""Two boundary samples per completed timer, training only."""
import torch
from torch.nn import functional as F
import chime as c


MARGIN=.005/2.   # timer targets are seconds divided by two
WEIGHT=9.
MAXIMUM=32


def pair_index(task):
    # Supervision from the teacher timeline. No forecast, target or sign
    # is returned to a Bank. Some random histories end before timer B.
    ms=torch.from_numpy(task.ms)
    batch=torch.arange(len(ms))
    result=[]
    for k in (0,1):
        start=torch.from_numpy(task.starts[:,k])
        due=ms[batch,start]+200*torch.from_numpy(task.digits[:,k])
        valid=due<=ms[:,-1]
        nearest=(ms-due[:,None]).abs().argmin(1)
        assert (nearest[valid]>start[valid]).all()
        result.append((batch[valid],nearest[valid]))
    return result


class Boundary:
    def __init__(self):
        self.sides=[[],[]]

    def add(self,feature,indices):
        for k,(i,j) in enumerate(indices):
            # First side should still be positive, second non-positive.
            before=F.pad(feature[i,j-1],(0,1),value=1.)
            now=F.pad(feature[i,j],(0,1),value=1.)
            self.sides[k].append(torch.cat((before,-now),0))

    def solve(self,stats,prior):
        new=prior.clone()
        notes=[]
        for k,points in enumerate(self.sides):
            feature=torch.cat(points).double()
            trial,record=refine(prior[:,k+1],stats.gram[k+1],feature)
            new[:,k+1]=trial
            notes.append(record)
        assert torch.equal(new[:,[0,3,4,5]],prior[:,[0,3,4,5]])
        return new,notes


def refine(centre,gram,signed):
    """Displacement objective around the exact least-squares solution.

    For a change u in raw coordinates the change in the original regularised
    training objective equals u.T @ quadratic @ u. Standardisation rescales
    its weight penalty by the raw variances. The intercept is unpenalised.
    Whitening by the original Cholesky factor makes the quadratic isotropic.
    """
    moment=gram/gram[-1,-1]
    variance=(moment.diagonal()-moment[-1].square()).clamp_min(0.)
    assert variance[-1]==0
    quadratic=moment+c.RIDGE*torch.diag(variance)
    transform=torch.linalg.solve_triangular(torch.linalg.cholesky(quadratic).T,
                                      torch.eye(len(centre),dtype=centre.dtype),upper=True)
    identity=torch.eye(len(centre),dtype=centre.dtype)
    argument=signed@transform
    initial=MARGIN-signed@centre
    k=WEIGHT/len(signed)
    cost=lambda u:u.square().sum()+k*(initial-argument@u).relu().square().sum()
    u=torch.zeros_like(centre)
    start=float(cost(u))
    for iteration in range(MAXIMUM):
        err=initial-argument@u
        residual=err.relu()
        gradient=u-k*argument.T@residual
        if gradient.norm().item()<1.e-12:
            break
        active=argument[err>0]
        change=torch.linalg.solve(identity+k*active.T@active,gradient)
        scale=1.
        base=cost(u)
        while scale>=2.**-25 and cost(u-scale*change)>base-1.e-5*scale*(gradient@change):
            scale*=.5
        if scale<2.**-25:
            break
        u=u-scale*change
    updated=centre+transform@u
    end=float(cost(u))
    assert torch.isfinite(updated).all() and end<=start+1.e-12
    return updated,dict(rows=len(signed),margin=MARGIN,weight=WEIGHT,steps=iteration+1,
           before=start,after=end,original_cost_gain=float(u.square().sum()),
           wrong_before=int((signed@centre<=0).sum()),wrong_after=int((signed@updated<=0).sum()))
