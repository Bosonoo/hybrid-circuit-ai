"""N2R. Simultaneous activity traces. No input to the sleep fit except internal state."""
from typing import NamedTuple
import torch
from consolidate import basis


class Day(NamedTuple):
    body: tuple
    coincidence: torch.Tensor
    association: torch.Tensor


def begin(net):
    body = net.start(1)
    b,k = body.matrix.shape[1:3]
    return Day(body,body.matrix.new_zeros(b,2*k,2*k),body.matrix.new_zeros(b,2*k,k))


def accumulate(key,write,gram,coincidence):
    # A fixed nonlinear encoding already present in the slow projection.
    z = basis(key)
    weighted = z.transpose(-1,-2)*(write.transpose(-1,-2)+.01)
    return gram+weighted@z,coincidence+weighted@key


def advance(agent,q,state):
    # The network takes the current user message and returns all the
    # state, plus its emitted tokens. Nothing else is carried forward.
    turn = agent.step([q],state.body)
    answer = agent.generate(turn)[0][0]
    return answer,Day(turn.state,*accumulate(turn.key[0],turn.write[0],
                                             state.coincidence,state.association))


def adjustment(a,b,m,rank):
    """Reduced-rank regression from accumulated correlations alone."""
    a,b,m = a.double(),b.double(),m.double()
    gram = a+.02*torch.eye(a.shape[-1],device=a.device,dtype=a.dtype)
    lower = torch.linalg.cholesky(gram)
    y = torch.linalg.solve_triangular(lower,b@m,upper=False)
    if rank is not None:
        _,_,vh = torch.linalg.svd(y,full_matrices=False)
        v = vh[:,:rank]
        y = (y @ v.transpose(-1,-2)) @ v
        reconstruction = (m @ v.transpose(-1,-2)) @ v
    else:
        reconstruction = m
    step = torch.linalg.solve_triangular(lower.transpose(-1,-2),y,upper=True)
    return step,reconstruction


def learn(slow,state,rank):
    m = state.body.matrix[0]
    a,b = state.coincidence,state.association
    delta,fit = adjustment(a,b,m,rank)
    previous = slow.clone()
    slow.add_(delta.to(slow.dtype))
    assert slow.isfinite().all()
    diff = slow.double()-previous.double()
    effective = torch.linalg.matrix_rank(diff,rtol=1e-5)
    if rank is not None:
        assert (effective<=rank).all()
    total = m.double().square().sum((1,2))
    err = ((m.double()-fit).square().sum((1,2))/total.clamp_min(1e-20)).sqrt()
    return dict(rank=effective.tolist(),relative=err.tolist(),energy=(1.-err.square()).tolist(),
                norm=total.sqrt().tolist(),sums=a.numel()+b.numel())
