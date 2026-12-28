"""COUNTERPOINT. Temporary draws from the original BOOKCLOTH assembly."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookcloth_say import torch,recent,subject,freeze
from counterpoint_cases import ARMS

# As in bookcloth_say.Talk.say, with a measured perturbation only during selection.
@torch.no_grad()
def draw(self,lines,previous,limit,arm,noise,first):
    variant="both"
    assert arm in ARMS and previous is not None
    assert (arm=="greedy")== (noise is None)
    assert first is None or (arm=="depart"and first.shape==(12,64))
    voltage_mask=torch.arange(4096,device=self.clock.buf.device).view(1,-1)
    logp=[]
    record0=[]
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
        means=z.masked_fill(~self.allowed,-torch.inf)
        proposal=z
        if noise is not None:
            proposal=z/(1.25 if arm=="warm"else 1.)
            if first is not None and 12<=k<64:
                piece=first[:,k:k+1]
                suppress=voltage_mask.eq(piece)&piece.ge(8)
                proposal=proposal-math.log(4.)*suppress.to(proposal.dtype)
            proposal=proposal+noise[k]
        unmasked=proposal.argmax(1)
        bad+=live&~self.allowed[unmasked]
        scored=proposal.masked_fill(~self.allowed,-torch.inf)
        best=scored.topk(2,1).values
        margin+=live&((best[:,0]-best[:,1])<=1.e-6)
        tok=scored.argmax(1)
        unaltered=means.log_softmax(1).gather(1,tok[:,None]).flatten()
        logp.append(torch.where(live,unaltered,0.))
        z0=z.argmax(1)
        record0.append(torch.where(live[:,None],torch.stack((z0,means.argmax(1)),1),-1))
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
    probe=torch.stack(logp,1).double()
    assert torch.isfinite(probe).all()and probe.max()<=0.
    base,mode=torch.stack(record0,-1).cpu().unbind(1)
    detail=dict(logp=probe.cpu().tolist(),proposal=base.tolist(),mode=mode.tolist())
    return record,(state,after,kept),detail


def prefix(sent,device):
    return torch.tensor([(s[:64]+[-1]*64)[:64]for s in sent["tape"]["ids"]],device=device)


def perturb(i,block,opportunity,length,device):
    assert i in (1,2,3)and block in (0,1)and 0<=opportunity<4
    generator=torch.Generator(device="cpu")
    generator.manual_seed(2844091+1000*i+10*block+opportunity)
    u=torch.empty((length,12,4096),dtype=torch.float32).exponential_(generator=generator)
    assert u.min()>0 and u.isfinite().all()
    return u.log_().neg_().to(device)


def select(records):
    assert len(records)==4
    def preference(r,k):
        series=r["detail"]["logp"][k]
        n=sum(t>=0 for t in r["output"]["tape"]["ids"][k])
        assert n and not any(series[n:]) and all(math.isfinite(t)and t<=0 for t in series[:n])
        return math.fsum(series[:n])/n
    return [max(range(4),key=lambda j:preference(records[j],k))for k in range(12)]


def pick(options,which):
    assert len(options)==4 and len(which)==12
    selected=[]
    for states in zip(*options,strict=True):
        rows=torch.stack(states,1)
        wanted=torch.tensor(which,device=rows.device)
        part=rows[torch.arange(12,device=rows.device),wanted].contiguous()
        assert all(torch.equal(part[k],states[j][k])for k,j in enumerate(which))
        selected.append(part)
    return tuple(selected)
