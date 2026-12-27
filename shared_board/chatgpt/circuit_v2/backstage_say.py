"""BACKSTAGE. BOOKCLOTH say() with optional sampling on a fixed initial span.

All changes are confined to choosing among legal pieces in free production.
On every step the author hears what it actually wrote. Retain the unmasked
maximum and its legality separately from the sampled piece.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import treadle_cell as recent
import bookcloth_cell as subject
from bobbin_say import Talk as Original, torch, cell, freeze


def draws(i,index):
    assert i in (1,2,3)and index in range(0,48,12)
    g=torch.Generator(device="cpu").manual_seed(29214011+1009*i+index)
    return torch.rand(64,12,generator=g,dtype=torch.float64)


def choose(z,u):
    assert u.shape==(len(z),)and u.device.type=="cpu"
    # Strict upper interval boundary. Avoid selecting a zero-mass piece.
    cumulative=z.detach().cpu().double().softmax(1).cumsum(1)
    assert torch.isfinite(cumulative).all()and (cumulative[:,-1]>.999999).all()
    needle=(u*cumulative[:,-1]).unsqueeze(1)
    selected=torch.searchsorted(cumulative,needle,right=True).squeeze(1)
    assert torch.isfinite(z.cpu().gather(1,selected[:,None])).all()
    return selected.to(z.device)


class Talk(Original):
    @torch.no_grad()
    def say(self,lines,previous=None,limit=128,variant='both',uniform=None):
        assert len(lines)==self.clock.buf.size(0) and 1<=limit<=256
        ck=self.clock
        net=self.net
        if previous is None:
            body=None
            bank=net.floor.initial(len(lines))
            past=subject.empty(bank)
        else:body,bank,past=previous
        assert past.shape==(len(lines),64+subject.ADDED)
        prefix=[([0]if previous is None else [])+[1,*self.lex.ids(s),3]for s in lines]
        ck.current.zero_()
        _,state=ck.advance(prefix,body)
        start=freeze(state)
        features=tuple(x.to(state.device)for x in self.surface.lines(lines))
        layer=net.threader if "threader" in net else None
        after,(signals,mode),(_,_,query),kept,prime,marks,gain=subject.contact(net.floor,layer,bank,features,past,variant)
        assert torch.isfinite(mode).all()and after.abs().max()<=1.
        active=True
        drive=net.inlet(signals,features,self.arm)
        assert torch.isfinite(drive).all()
        ck.current.copy_(drive[:,None])
        ck.x.fill_(2)
        result=ck.one()
        raw=result[:,:4096]
        state=result[:,4096:].clone()
        marker=freeze(state)
        ck.buf.copy_(state)
        ck.ticks+=1
        live=torch.ones(len(lines),dtype=torch.bool,device=state.device)
        last=torch.full_like(live,2,dtype=torch.long)
        bad=torch.zeros_like(last)
        margin=torch.zeros_like(last)
        tape=[]
        finite=torch.isfinite(signals).all()
        trace=raw.new_zeros(len(lines),15)
        assert "treadle"in net and net.treadle.arm=="carry"
        assert kept.isfinite().all() and kept[:,:64].norm(dim=-1).max()<=1.0001 and kept[:,64:].abs().max()<=1.0001
        if prime is not None:assert prime.isfinite().all()
        best_legal=[]
        for k in range(limit):
            if "treadle" in net:
                z,branches,current=recent.advance(net,ck.v,raw,last,signals,mode,trace)
                if k==0:
                    inherited=net.relay(ck.v,raw,last,signals,mode,active)
                    assert torch.equal(z,inherited[0]) and torch.equal(branches,inherited[1])
                    if prime is not None:
                        branches=branches+prime
                        z=recent.project(net.relay,branches,raw,signals)
                        current=branches.softmax(1)[:,2:]
                trace=torch.where(live[:,None],current,trace)
            else:
                z,branches=net.relay(ck.v,raw,last,signals,mode,active)
            finite=finite&torch.isfinite(z).all()
            unmasked=z.argmax(1)
            bad+=live&~self.allowed[unmasked]
            scored=z.masked_fill(~self.allowed,-torch.inf)
            best=scored.topk(2,1).values
            margin+=live&((best[:,0]-best[:,1])<=1.e-6)
            tok=scored.argmax(1)
            if uniform is not None:
                best_legal.append(torch.where(live,tok,-1))
                if k<len(uniform):tok=choose(scored,uniform[k])
            frame=torch.stack((tok,unmasked,branches.argmax(1),raw.argmax(1)),1)
            tape.append(torch.where(live[:,None],frame,-1))
            ck.x[:,0].copy_(tok)
            keep=tok.ge(8)&live
            ck.current.copy_((drive*keep[:,None]).unsqueeze(1))
            result=ck.one()
            state=torch.where(live[:,None],result[:,4096:],state)
            ck.buf.copy_(state)
            raw=result[:,:4096]
            ck.ticks+=1
            live&=tok!=3
            trace=trace*live[:,None]
            last=tok
            if not live.any():break
        assert finite and torch.isfinite(state).all()
        chosen,attempt,routes,solo=torch.stack(tape,-1).cpu().unbind(1)
        record=dict(tape=dict(start=start,end=freeze(state),ids=chosen.tolist(),bad=bad.tolist()),
                    marker=marker,drive=freeze(drive),input=freeze(query),signals=freeze(signals),bank=freeze(after),
                    routes=routes.tolist(),attempt=attempt.tolist(),solo=solo.tolist(),
                    ties=margin.tolist())
        if "treadle" in net:
            assert trace.isfinite().all()
            record["current"]=freeze(trace)
        if prime is not None:
            p,y,force=marks
            record.update(prime=freeze(prime),choice=p.argmax(1).tolist(),
                          location=y.argmax(1).tolist(),force=force[:,0].tolist(),
                          score=freeze(p),mass=freeze(y))
        record["subject"]=freeze(kept[:,:64].contiguous())
        record["trace_word"]=freeze(kept[:,64:].contiguous())
        record["borrow"]=gain[:,0].tolist()
        # Diagnostics go into the examiner record only, after free generation.
        # No answer class, reference spelling or index selects these 15 sites.
        top=(signals@net.relay.book.t()).topk(2,dim=-1)
        evidence=torch.where(top.values[:,:,0]>top.values[:,:,1],top.indices[:,:,0],-1)
        record["lexical"]=evidence.tolist()
        record["rowquery"]=[freeze(row)for row in query.cpu()]
        record["rowsubject"]=[freeze(row)for row in kept[:,:64].cpu()]
        if uniform is not None:
            record["best_legal"]=torch.stack(best_legal,1).tolist()
        return record,(state,after,kept)
