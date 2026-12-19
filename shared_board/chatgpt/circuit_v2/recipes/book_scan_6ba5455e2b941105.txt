"""Prefix of affine RC updates. Serial implementation is the numeric reference."""
import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton=None


def serial(a,b,start):
    v=start
    out=[]
    for f,q in zip(a.unbind(1),b.unbind(1)):
        v=f*v+q
        out.append(v)
    return torch.stack(out,1)


if triton is not None:
    @triton.jit
    def _compose(al,bl,ar,br):
        return ar*al, ar*bl+br

    @triton.jit
    def _prefix(A,B,V,OUT,T:tl.constexpr,C:tl.constexpr,W:tl.constexpr,K:tl.constexpr):
        i=tl.program_id(0)
        j=tl.program_id(1)*W+tl.arange(0,W)
        carry=tl.load(V+i*C+j)
        for first in tl.range(0,T,K):
            t=first+tl.arange(0,K)
            pos=(i*T+t[:,None])*C+j[None,:]
            a=tl.load(A+pos)
            b=tl.load(B+pos)
            p,q=tl.associative_scan((a,b),0,_compose)
            y=q+p*carry[None,:]
            tl.store(OUT+pos,y)
            carry=tl.sum(tl.where(t[:,None]==first+K-1,y,0.),0)

    @triton.jit
    def _reverse(A,Y,DY,V,DA,DB,DV,T:tl.constexpr,C:tl.constexpr,W:tl.constexpr,K:tl.constexpr):
        i=tl.program_id(0)
        j=tl.program_id(1)*W+tl.arange(0,W)
        carry=tl.full((W,),0.,tl.float32)
        base=tl.load(V+i*C+j)
        for first in tl.range(0,T,K):
            t=T-1-first-tl.arange(0,K)
            pos=(i*T+t[:,None])*C+j[None,:]
            after=tl.load(A+pos+C,mask=t[:,None]<(T-1),other=0.)
            g=tl.load(DY+pos)
            p,q=tl.associative_scan((after,g),0,_compose)
            grad=q+p*carry[None,:]
            prev=tl.load(Y+pos-C,mask=t[:,None]>0,other=0.)
            prev=tl.where(t[:,None]>0,prev,base[None,:])
            tl.store(DA+pos,grad*prev)
            tl.store(DB+pos,grad)
            carry=tl.sum(tl.where(t[:,None]==T-first-K,grad,0.),0)
        tl.store(DV+i*C+j,carry*tl.load(A+i*T*C+j))


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,b,v):
        n,t,c=a.shape
        out=torch.empty_like(a)
        _prefix[(n,c//32)](a,b,v,out,t,c,32,16,num_warps=2)
        ctx.save_for_backward(a,out,v)
        return out

    @staticmethod
    def backward(ctx,dy):
        a,out,v=ctx.saved_tensors
        n,t,c=a.shape
        da,db,dv=torch.empty_like(a),torch.empty_like(out),torch.empty_like(v)
        _reverse[(n,c//32)](a,out,dy.contiguous(),v,da,db,dv,t,c,32,16,num_warps=2)
        return da,db,dv


def scan(a,b,v,fast=True):
    if fast and a.is_cuda and a.dtype==torch.float32 and a.size(1)%16==0 and a.size(2)%32==0:
        if triton is None:
            raise RuntimeError("Use serial reference when Triton is unavailable")
        return _Scan.apply(a.contiguous(),b.contiguous(),v.contiguous())
    return serial(a,b,v)
