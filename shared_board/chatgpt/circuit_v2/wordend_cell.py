"""WORDEND. Instrument the existing read without feeding any test answers into it."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inset_cell import Reading,DIGITS,LINES
from refrain_run import where
from autograph_cases import signature

STOP=3
EPS=2.e-6


def limit(p,q,mask):
    """Tie boundary when the writer wants another piece but the page wants to stop.

    Let d=p[rival]-p[stop]>0 and f=q[stop]-q[rival]>=0.
    The stop beats this rival if weight >= d/(d+f). It must beat all rivals.
    Compute on original softmax probabilities. The printable mask is applied
    after mixing. Disallowed probability mass still matters to the mixture.
    """
    assert mask[STOP] and p.shape==q.shape==mask.shape and p.ndim==1
    d=p-p[STOP]
    f=q[STOP]-q
    live=mask & (d>0)
    if not bool(live.any()) or bool((f[mask]<0).any()):
        return -1.
    return float((d[live]/(d[live]+f[live])).max())


def info(x,y,logits,mask,remain,enabled,released,r,weight):
    # The model is float32. Measure the bound in float64, independently.
    p=x.double().softmax(0)
    q=y.double().softmax(0)
    w=float(weight)
    assert 0.<=w<=1. and 0.<=remain<=1.
    z=p*(1.-w)+q*w
    filtered=lambda arg:arg.masked_fill(~mask,-torch.inf)
    pick=lambda arg:int(filtered(arg).argmax())
    letter=pick(logits)
    own=pick(x)
    document=pick(y)
    combined=pick(z)
    delta=float(filtered(z).max()-z[letter])
    assert delta<=EPS
    # These checks are conditional at this position, without advancing the body.
    # A local intervention cannot establish a successful completed sentence.
    alt=z.clone()
    alt[STOP]=(1.-w)*p[STOP]
    change=pick(alt)
    diff=filtered(z).topk(2).values
    margin=float(diff[0]-diff[1])
    boundary=limit(p,q,mask)
    a=own!=STOP and document==STOP
    if a and margin>EPS:
        assert boundary>=0 and (letter==STOP)==(w>=boundary)
    hand=float((2.*enabled.sigmoid()-1.).clamp_min(0.))
    release=float(released.sigmoid())
    native_stop=float(y.softmax(-1)[STOP])
    alternative=hand*remain*(1.-float(q[STOP])*release)
    assert abs(w-hand*remain*(1.-native_stop*release))<EPS
    return dict(stop=int(letter==STOP),body_end=int(own==STOP),page_end=int(document==STOP),
        blocked=int(not mask[int(logits.argmax())]),native_blocked=int(not mask[int(x.argmax())]),
        printed_blocked=int(not mask[int(y.argmax())]),same=int(own==letter),
        different=int(own!=document),same_probability=int(combined==letter),
        writer_stop=float(p[STOP]),paper_stop=float(q[STOP]),combined_stop=float(z[STOP]),
        body_top=float(p[own]),page_top=float(q[document]),combined_top=float(z[letter]),
        writer_printable=float(p[mask].sum()),paper_printable=float(q[mask].sum()),
        weight=w,native_stop=native_stop,precision_gap=abs(w-alternative),hold=float(remain),gate=hand,release=release,release_logit=float(released),
        pressure=float(r),boundary=boundary,margin=margin,residual=delta,tie=int(margin<=EPS),
        beyond=int(a and w>=boundary),oppose=int(a),zero_change=int(own!=letter),
        suppress_change=int(change!=letter),suppress_end=int(change==STOP),
        suppress_agree=int(change==own),next_digest=signature([letter,own,document,change]))


class Listen:
    def __init__(self,reader):
        self.reader=reader
        self.ordinary=None

    def net(self,x,state):
        y,t=self.reader.net(x,state)
        self.ordinary=y[:,0]
        return y,t


def table(field,state):
    bank,word,enable,release,level=state[-1]
    active=word.view(-1,DIGITS,LINES)
    current=Reading(active,None,enable[:,0],release[:,0],level[:,0])
    scores,g=field.currents(current)
    weights=g*level
    # Exact native gate with the same precision and batch shape as the running circuit.
    stop=scores.softmax(-1)[:,0,STOP]
    use=(2.*enable[:,0].sigmoid()-1.).clamp_min(0.)*(level[:,0]>0.)
    rebuilt=use*(1.-stop*release[:,0].sigmoid())*level[:,0]
    assert torch.equal(rebuilt,weights[:,0])
    return scores,weights,level[:,0],enable[:,0],release[:,0]


def listen(author,stage,view,docs):
    # Same start, mask and feedback as the original greedy decoder. Only after
    # the choice can the examiner compare an output with the saved transcript.
    size=len(docs)
    allowed=torch.ones(size,dtype=torch.bool)
    raw=stage[0]
    logits,s=author.admit(stage,allowed,view)
    alive=allowed.clone()
    path=[[] for _ in range(size)]
    evidence=[[] for _ in range(size)]
    mask=author.port.mask
    reader=author.reader
    tap=Listen(reader)
    author.reader=tap
    try:
        for pos in range(DIGITS):
            picked=logits.float().masked_fill(~mask,-torch.inf).argmax(-1)
            scores,g,rem,en,rel=table(author.field,s)
            reconstructed=author.field.combine(raw,(scores,g),0)
            assert torch.equal(reconstructed[alive],logits[alive])
            for j in torch.nonzero(alive).flatten().tolist():
                choice=int(picked[j])
                ref=docs[j]["ids"]
                assert (choice==ref[pos] if pos<len(ref) else
                        choice==STOP and pos==len(ref) and docs[j]["reason"]=="end")
                z=info(raw[j],scores[j,0],logits[j],mask,float(rem[j]),en[j],rel[j],
                       scores[j,0,STOP],g[j,0])
                path[j].append(choice)
                evidence[j].append(dict(pos=pos,prefix=signature(path[j][:-1]),**z))
            if not bool((alive & (picked!=STOP)).any()) or pos+1==DIGITS:
                break
            out,proposed=author.net(picked[:,None],s)
            s=where(alive,proposed,s)
            alive=alive & (picked!=STOP)
            logits=out[:,0]
            raw=tap.ordinary
    finally:
        author.reader=reader
    for row,d in zip(path,docs,strict=True):
        desired=d["ids"]+([STOP] if d["reason"]=="end" else [])
        assert row==desired[:DIGITS]
    return evidence
