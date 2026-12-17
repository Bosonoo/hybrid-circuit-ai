"""Experimental impedance change on the legacy rehearsal strobe.

The mixed-rate switch lives inside the model, acts row by row and has
no effect during pure pixel-driven use. No output is masked.
"""
import torch


def route(module,args,kwargs):
    sensory,charge,*rest=args
    text=rest[0] if rest else kwargs.get("text")
    valid=rest[1] if len(rest)>1 else kwargs.get("valid")
    if text is not None:
        assert valid is not None
        sensory=torch.where(valid[...,None],0.,sensory)
        return (sensory,charge,*rest),kwargs


def isolate(net):
    return net.core.register_forward_pre_hook(route,with_kwargs=True)
