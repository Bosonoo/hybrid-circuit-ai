"""TIDEMARK. Closed-form competition inside one RIVET symbol transition.

The extra read returns through the same signed conductances. None of the
intermediate reads writes, emits or steps the language cascade a second time.
"""
import math
import torch
from torch.nn import functional as F
from book_cell import norm


CAP=4
COUPLING=.40
EPS=.10
FLOOR=.015


def unit(x,floor=.25):
    return x*torch.rsqrt(x.square().sum(-1,keepdim=True)+floor)


def settle(matrix,source,allow=None):
    """allow gives a fixed budget per item. None enables adaptive stopping.

    The transpose product is charged on each read, including the last.
    The metering output and budget do not change the read except for its count.
    """
    n,h,d=matrix.shape
    assert (h,d)==(32,192) and source.shape==(n,h)
    if allow is not None:
        assert allow.shape==(n,) and allow.dtype==torch.long
        assert bool(((allow>=1)&(allow<=CAP)).all())
    out=matrix.new_zeros(n,d)
    counts=torch.zeros(n,dtype=torch.long,device=matrix.device)
    index=torch.arange(n,device=matrix.device)
    first=unit(source)
    q=first
    row=torch.rsqrt(FLOOR+matrix.square().mean(-1))
    # Scale the feedback relative to the stimulus. A missing cue cannot
    # manufacture current just by spending additional time.
    amp=source.norm(dim=-1,keepdim=True)
    for j in range(1,CAP+1):
        bank=matrix[index]
        local=q if j==1 else q[index]
        echo=(bank*local[:,:,None]).sum(-2)
        out[index]=echo
        counts[index]+=1
        scaled=echo*torch.rsqrt(FLOOR+echo.square().mean(-1,keepdim=True))
        similarity=(bank*scaled[:,None]).mean(-1)*row[index]
        evidence=similarity*similarity.abs()
        proposal=unit(source[index]+COUPLING*amp[index]*unit(evidence,.0025))
        if allow is None:
            more=(proposal-local).norm(dim=-1)>EPS
        else:
            more=allow[index]>j
        if j==CAP or not bool(more.any()):
            break
        if j==1:
            q=first.clone()
        q[index]=proposal
        index=index[more]
    if allow is not None:
        assert torch.equal(counts,allow)
    return out,counts


def respond(net,tokens,prior,budget):
    """Single ordinary assistant-side contact. Return logits, new state and meter."""
    assert tokens.ndim==2 and tokens.shape[-1]==1 and tokens.device.type=="cpu"
    assert bool(((tokens==2)|(tokens==3)|(tokens>=8)).all())
    assert not bool(prior[-1][1].any())
    assert net.retain and len(prior)==net.depth+1
    reset=tokens.eq(0).unsqueeze(-1)
    stimulus=net.embedding(tokens)*math.sqrt(net.d)
    x=stimulus
    states=[]
    for i,(layer,pair) in enumerate(zip(net.layers,prior[:-1],strict=True)):
        if i==2:
            charge,trigger,tail=net.deposit(norm(x),pair[1],stimulus,tokens,prior[-1])
            assert torch.equal(prior[-1][0],tail[0]) and torch.equal(prior[-1][1],tail[1])
        if i==net.depth-1:
            v=norm(x)
            q=trigger+torch.tanh(net.address(v).float())
            echo,reads=settle(charge.view(len(tokens),net.rows,net.width),q[:,0],budget)
            echo=echo[:,None]
            echo=echo*torch.rsqrt(net.support+echo.square().mean(-1,keepdim=True))
            echo=F.pad(echo,(0,net.d-net.width))
            feed,out=torch.tanh(net.couple(v).float()).chunk(2,-1)
            x=x+feed*echo
        x,pair=layer(x,pair,reset)
        states.append(pair)
    v=norm(x)+3.*out*echo
    return F.linear(v,net.embedding.weight)[:,0],tuple(states)+(tail,),reads
