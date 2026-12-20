"""CROSSWIRE. Causal interventions on existing electrical state, offline only.

Switching a write never substitutes a label or replays a prior conversation.
The clock, speaker, recurrent layers and every read stay active. Swaps and
phase boundaries are external diagnostic controls. No inference-time claim.
"""
from contextlib import contextmanager
import itertools
import torch

PUT=("keep","freeze_r","freeze_p","freeze_rp")
ALT=("from_r","from_p","give_r","give_keys","give_values","give_panel","give_all",
     "give_query_r","give_query_p","give_queries")
NATIVE=("now","assistant","user","restore","swap")


def cuts(n):
    layers=PUT[:2**n]
    return tuple(itertools.product(layers,repeat=2))


def alternates(n):
    if n==2:
        return ALT
    if n==1:
        return ("give_r","give_query_r")
    return ()


def flip(z):
    assert z.shape[0]%2==0
    return z[torch.arange(len(z),device=z.device)^1]


def donor(s,op,n):
    """Swap stored contacts only, in a state with clean banks on a delayed carrier."""
    assert op in alternates(n)
    q=list(s)
    if op in ("give_r","give_all"):
        signed,latch=s[-n]
        q[-n]=flip(signed),latch
    if op in ("give_keys","give_values","give_panel","give_all"):
        panel,lag=s[-1]
        v=panel.view(-1,32,192)
        a,b=v.split((96,96),dim=2)
        if op!="give_values":
            a=flip(a)
        if op!="give_keys":
            b=flip(b)
        q[-1]=torch.cat((a,b),2).flatten(1),lag
    return tuple(q)


@contextmanager
def intervene(net,n,policy="keep",query="none"):
    """Install switches on one instance for the specified span, restoring on any exit.

    A paired read query comes from the opposite history at the same tick.
    Only its addressing drive is exchanged. Stored data never cross here.
    """
    assert policy in PUT[:2**n]
    assert query=="none" or query in alternates(n) and query.startswith("give_quer")
    records=[]
    hooks=[]
    freeze_r=policy in ("freeze_r","freeze_rp")
    freeze_p=policy in ("freeze_p","freeze_rp")
    query_r=query in ("give_query_r","give_queries")
    query_p=query in ("give_query_p","give_queries")
    def replace(name,fn):
        if name in vars(net):
            raise RuntimeError("Do not nest switches")
        setattr(net,name,fn)
        records.append(name)
    def exchanged(layer,args,out):
        return flip(out)
    try:
        if freeze_r or query_r:
            original=net.deposit
            def deposit(drive,old,stim,tokens,bank):
                history,trigger,tail=original(drive,old,stim,tokens,bank)
                if freeze_r:
                    # A BOS clears the matrix. Reader padding is masked by
                    # its ordinary where() before any subsequent tick.
                    reset=tokens.eq(0).long().cumsum(1).ne(0)
                    history=bank[0][:,None,:].expand_as(history).masked_fill(reset[:,:,None],0.)
                    tail=(history[:,-1].contiguous(),tail[1])
                if query_r:
                    trigger=flip(trigger)
                return history,trigger,tail
            replace("deposit",deposit)
            if query_r:
                hooks.append(net.address.register_forward_hook(exchanged))
        if freeze_p:
            def idle(tokens,listener):
                return torch.zeros_like(tokens,dtype=torch.bool)
            replace("eligible",idle)
        if query_p:
            # Probe and follower together specify the read drive. Panel
            # key and lag contacts in each receiving circuit remain local.
            hooks.append(net.probe.register_forward_hook(exchanged))
            original_read=net.read
            def read(v,panel,code,active):
                return original_read(v,panel,flip(code),active)
            replace("read",read)
        yield
    finally:
        for hook in hooks:
            hook.remove()
        for name in reversed(records):
            delattr(net,name)


def held(s,u,n,way):
    if way in ("freeze_r","freeze_rp"):
        assert torch.equal(s[-n][0],u[-n][0])
    if way in ("freeze_p","freeze_rp"):
        assert torch.equal(s[-1][0],u[-1][0])
