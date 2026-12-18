"""Learn equivalent opening contacts. No string or search in the policy.

A training pair with the same remainder and two different first words
illustrates an allowed variation. Translate that variation to the time of
the decision by the existing linear decay and rotation, at training time.
"""
from collections import defaultdict
import torch
from assent import support
from fit_two import trace
from series_order import rotate
from two_paint import capture
import two_school as old
import width_world as lab


def split(text):
    word,space,rest=text.partition(" ")
    assert word and space and rest
    return word+space,rest


def equivalents(net,pad,lines):
    # Equality is on the old role currents, so example colours, houses
    # and door types need not be equal. No pair is labelled as a synonym.
    parts=[split(line) for line in lines]
    suffix=trace(net,pad,[p[1] for p in parts]).phrase
    groups=defaultdict(set)
    for (head,_),observed in zip(parts,suffix,strict=True):
        groups[tuple(observed.tolist())].add(head)
    pairs=set()
    for cluster in groups.values():
        for a in cluster:
            for b in cluster:
                if a<b:
                    pairs.add((a,b))
    return sorted(pairs),len(groups)


def variations(net,pad,earlier,later):
    pairs,count=equivalents(net,pad,earlier)
    samples={}
    for a,b in pairs:
        left,right=trace(net,pad,[a,b]).phrase
        for s in later:
            head,other=split(s)
            if head not in (a,b):
                continue
            length=int((net.spelling_active[pad.encode(other)]<.5).sum())
            key=(a,b,length)
            if key in samples:
                continue
            delta=left-right
            for _ in range(length):
                delta=rotate(delta[None],torch.zeros_like(delta)[None])[0]
            samples[key]=delta
    if not samples:
        raise ValueError("No shared opening")
    return torch.stack(list(samples.values())),dict(groups=count,pairs=pairs,lengths=[k[2] for k in samples])


def expand(basis,changes,shift=False):
    extra=rotate(changes,torch.zeros_like(changes)) if shift else changes
    result,_=support(torch.cat((basis,extra),0))
    return result


def fit(net,pad,seed):
    earlier=[x[0] for x in old.practice(seed)]
    later=lab.practice(seed)
    bases,shifted,info=[],[],[]
    for j,examples in enumerate(later):
        delta,t=variations(net,pad,earlier,examples)
        original=net.tool_words[j]
        base=expand(original,delta)
        wrong=expand(original,delta,True)
        assert len(wrong)==len(base)
        bases.append(base)
        shifted.append(wrong)
        info.append(dict(**t,n=len(examples),prior=len(earlier),rank=len(base)))
    return torch.stack(bases),torch.stack(shifted),info


def assess(arm,weights):
    responses=torch.cat([capture(arm,x)[1] for x in weights],1)
    # At evaluation the demonstrated chart must be present, the desired
    # width unique and the common two-role colour checks successful.
    return responses&(responses.sum(1,keepdim=True)==1.)
