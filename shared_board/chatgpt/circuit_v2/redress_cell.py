"""REDRESS. Stand-alone signed state updates. No final choice, extra state or teacher.

The independent diagonal rule is the reference from book_rivet.Rivet.deposit.
Inputs are [batch,time,row], [batch,time,row], [batch,time,value], and two
[batch,time] boolean masks for real owner content and boundary reset.
"""
import torch


def operators(k,rate,value,owner,reset,mode):
    """Produce a simultaneous affine transition for all addressed rows."""
    assert k.shape==rate.shape and k.shape[:2]==value.shape[:2]==owner.shape==reset.shape
    assert mode in ("original","attenuated","corrected")
    g=rate*owner.unsqueeze(-1)
    a=1.-g*k.abs()
    b=g*k
    key=k/k.abs().sum(-1,keepdim=True).clamp_min(1.)
    rest=key.abs().sum(-1,keepdim=True)-key.abs()
    if mode!="original":
        b=b/(1.+rest)
    A=torch.diag_embed(a)
    if mode=="corrected":
        # Remove the diagonal rather than subtracting our own row twice.
        terms=b.unsqueeze(-1)*key.unsqueeze(-2)
        off=terms.masked_fill(torch.eye(k.shape[-1],dtype=torch.bool,device=k.device),0.)
        A=A-off
    return (A.masked_fill(reset[:,:,None,None],0.),
            b.masked_fill(reset[:,:,None],0.))


def tree(A,B,initial):
    """Prefix scan of (A,B) maps. Compose adjacent pairs then fill gaps."""
    length=A.shape[1]
    assert length>=1
    if length==1:
        return A@initial[:,None]+B
    n=2*(length//2)
    right=A[:,1::2]
    joint=right@A[:,:n:2]
    shift=right@B[:,:n:2]+B[:,1::2]
    done=tree(joint,shift,initial)
    left=A[:,::2]
    prev=torch.cat((initial[:,None],done),dim=1)[:,:left.shape[1]]
    more=left@prev+B[:,::2]
    # Pad only the missing last odd output, then slice it off.
    together=torch.stack((more[:,:length//2],done),dim=2).flatten(1,2)
    if length%2:together=torch.cat((together,more[:,-1:]),dim=1)
    return together


def update(initial,k,rate,value,owner,reset,mode):
    A,b=operators(k,rate,value,owner,reset,mode)
    return tree(A,b.unsqueeze(-1)*value.unsqueeze(-2),initial)


def reference(initial,k,rate,value,owner,reset,mode):
    """Serial direct recurrence with a separate calculation of cross-row credit."""
    memory=initial
    outputs=[]
    for step in range(k.shape[1]):
        key=k[:,step]
        g=rate[:,step]
        v=value[:,step,None]
        q=key/torch.maximum(torch.linalg.vector_norm(key,ord=1,dim=-1,keepdim=True),
                           key.new_ones((len(key),1)))
        size=g*key.abs()
        retained=(1-size).unsqueeze(2)*memory
        raw=g*key
        if mode!="original":
            raw=raw/(1.+q.abs().sum(-1,keepdim=True)-q.abs())
        if mode=="corrected":
            predicted=q[:,:,None]*memory
            v=v-(predicted.sum(1,keepdim=True)-predicted)
        candidate=retained+raw.unsqueeze(2)*v
        memory=torch.where(owner[:,step,None,None],candidate,memory)
        memory=memory.masked_fill(reset[:,step,None,None],0.)
        outputs.append(memory)
    return torch.stack(outputs,dim=1)
