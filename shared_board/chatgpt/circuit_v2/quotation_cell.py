"""QUOTATION. A second decision after seeing the page, before the first reply."""
import torch
from inset_cell import ROWS,TOTAL

LIMIT=1./32.


def agreement(ordinary,visible,allowed):
    # Bounded overlap, no candidate spelling lookup, target or query class.
    assert ordinary.shape==visible.shape and ordinary.shape[1]==len(allowed)
    assert allowed.dtype==torch.bool and allowed[3] and allowed.any()
    p=ordinary.double().masked_fill(~allowed,-torch.inf).softmax(-1)
    q=visible.double().masked_fill(~allowed,-torch.inf).softmax(-1)
    z=(p*q).sum(-1)/p.max(-1).values
    assert torch.isfinite(z).all() and ((z>=0.)&(z<=1.+1.e-12)).all()
    return z


def apply(writer,stage,old):
    scores,observed=old
    body,slot=observed[:-1],observed[-1]
    bank,word,gate,release,lit=slot
    base,_,cue=stage
    page=writer.field.read(bank.view(len(bank),ROWS,TOTAL),cue)
    assert torch.equal(word,page.value.flatten(1))
    assert torch.equal(lit,page.level.gt(0.).float().unsqueeze(1))
    raw=page._replace(enable=gate[:,0],release=release[:,0])
    currents=writer.field.currents(raw)
    assert torch.equal(scores,writer.field.combine(base,currents,0))
    z=agreement(base,currents[0][:,0],writer.port.mask)
    allowed=(gate[:,0]>0.)&(lit[:,0]>0.)
    use=allowed&(z>=LIMIT)
    internal=allowed&(page.enable>0.)
    retained=gate*use.float().unsqueeze(1)
    readout=raw._replace(enable=retained[:,0])
    new=writer.field.combine(base,writer.field.currents(readout),0)
    assert torch.equal(new[use],scores[use]) and torch.equal(new[~use],base[~use])
    # Neither choice erases the admitted sensory trace.
    state=body+((bank,word,retained,release,lit),)
    return (new,state),dict(support=z.tolist(),copy=use.int().tolist(),native=internal.int().tolist(),
                    contact=page.enable.tolist(),active=allowed.int().tolist())
