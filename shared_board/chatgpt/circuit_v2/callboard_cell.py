"""Frozen first-contact diagnostic. All branches end before feedback to the author."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilothouse_cell as link
import stagebox_run as source
import cantilever_material as sensor
import treadle_cell as relay
from stagebox_run import torch,fingerprint,pin

CUTS=("joint","release","noroute","neither","bare","vocabulary")
READERS=("control",*sensor.ARMS)


def choice(z,allowed,branch):
    assert z.shape==(1,4096)and allowed.shape[-1]==4096 and z.isfinite().all()
    assert allowed.dtype==torch.bool and allowed.reshape(-1)[3]
    full=z[0].argmax().item()
    first=z.masked_fill(~allowed,-torch.inf).argmax().item()
    delta=z.clone()
    delta[0,3]=-torch.inf
    gap=(delta.amax()-z[0,3]).item()
    assert abs(gap)<=1.e-6 or (full!=3)==(gap>0)
    return dict(attempt=full,emit=first,branch=branch,illegal=int(first!=full),
                gap=round(1.e6*gap),tie=int(abs(gap)<=1.e-6),stamp=fingerprint(z))


def split(a,b,signals,pulse,old,before):
    assert a*b==0 and 0<=a<=1 and 0<=b<=1
    # If a command did not contribute, that cut leaves the computation untouched.
    both=signals,pulse
    plain=old,before
    if not b:assert torch.equal(signals,old)
    if not a and not b:assert torch.equal(pulse,before)
    return dict(joint=both,release=plain if a else both,noroute=plain if b else both,
                neither=plain,bare=(old,None))


def outcomes(net,v,raw,mode,choices,allowed):
    last=torch.tensor([2],dtype=torch.long)
    trace=raw.new_zeros(1,15)
    result={}
    for name,(sig,pulse)in choices.items():
        free,weights,_=relay.advance(net,v,raw,last,sig,mode,trace)
        if pulse is not None:
            weights=weights+pulse
            free=relay.project(net.relay,weights,raw,sig)
        result[name]=choice(free,allowed,int(weights.argmax(1)))
    result["vocabulary"]=choice(raw,allowed,-1)
    assert tuple(result)==CUTS
    return result


def passive(heads,obs,live,blank):
    trials={}
    variants=dict(live=live,alone=blank)
    for key,reading in variants.items():
        paired=sensor.paired(obs,(reading[0],reading[2]))
        out={}
        for a,net in heads.items():
            logits,_,_=net(obs if a=="control"else paired)
            assert logits.shape==(1,4)and torch.isfinite(logits).all()
            scores=logits[0]
            out[a]=dict(pick=int(scores.argmax()),lead=round(float(scores[0]-scores[1])*1.e6),
                        gap=round(float(scores.sort(descending=True).values[:2].diff().neg())*1.e6))
        trials[key]=out
    for a in ("control","sweep","sweepcov"):assert trials["live"][a]==trials["alone"][a]
    return trials


@torch.no_grad()
def first(author,heads,p,line,prior,blank):
    # The only inputs for recomputing an actual decision are the earlier state,
    # current request and frozen parameters. No expected answer, branch or card index.
    body,bank,past=prior
    ck=author.clock
    net=author.net
    prefix,pos=source.cell.align(author.lex,line)
    stored=[]
    def capture(layer,args,y):
        stored.append(y[0].detach().clone())
    tap=net.writer.base.layers[5].register_forward_hook(capture)
    try:
        ck.current.zero_()
        ck.advance([prefix[1:]],body)
    finally:tap.remove()
    assert len(stored)==len(prefix)-1
    volts=torch.cat(stored,1)[:,[k-1 for k in pos]]
    live=source.features(author,p,line,volts)
    seen=author.surface.lines([line])
    cache,_=link.separate(bank)
    obs=link.speech.observe(net.threader,seen,cache)
    before=[]
    original=author.engine.step
    def record(*args):
        value=original(*args)
        before.append(value[0])
        return value
    with patch.object(author.engine,"step",record):
        after,(signals,mode),_,_,pulse,_,_,details=author.signals(net,net.threader,bank,seen,past)
    original,=before
    _,(old,raw_mode),_,_,native,_,_,native_details=original
    assert torch.equal(raw_mode,mode)
    order,_,_,_,_,_,_,_,a,b=author.sample
    choices=split(float(a),float(b),signals,pulse,old,native)
    drive=author.drive(signals,seen,details)
    assert torch.equal(drive,author.drive(old,seen,native_details))
    ck.current.copy_(drive[:,None])
    ck.x.fill_(2)
    raw=ck.one()[:,:4096]
    results=outcomes(net,ck.v,raw,mode,choices,author.allowed)
    assert results["neither"]==results["noroute"if b.item()else"release"]
    if not a.item():assert results["joint"]==results["release"]
    if not b.item():assert results["joint"]==results["noroute"]
    # Read only after the actual first contact has been computed.
    votes=passive(heads,obs,live,blank)
    return dict(results=results,readers=votes,order=int(order.argmax()),a=round(float(a)*1.e6),
        b=round(float(b)*1.e6),volts=fingerprint(volts),input=fingerprint(live[0]),
        memory=fingerprint(after),features=fingerprint(obs[0]),drive=fingerprint(drive))
