"""SEAFARER. A single current from owner text to the language relay, with a writing metric."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archway_say as prior
from archway_say import (switch,subject,nn,v,torch,F,ADDR,WIDTH,CHOICES,recent,Original,cell,freeze)


class Reader(nn.Module):
    def __init__(self,earlier,command):
        super().__init__()
        self.local=earlier.local
        self.choose=earlier.choose
        self.echo=earlier.echo
        self.command=command

    def forward(self,obs):
        x,_,valid=obs
        drive,rank=self.command(obs)
        site=(self.choose(self.local(x).tanh()).squeeze(-1)+16.*x[:,:,switch.FEATURE-1])
        return drive,site.masked_fill(~valid,-1.e4)

    def quality(self,x):return self.echo(x).squeeze(-1)


def write(bank,reg,addresses,prob,values):
    # Device version of STOWAGE Register. No current question label enters a write.
    key=addresses
    prior_metric=torch.eye(ADDR,device=bank.device,dtype=bank.dtype)+4.*reg
    b=torch.linalg.solve(prior_metric,key.transpose(1,2)).transpose(1,2)
    b=b/(b*key).sum(2,True).clamp_min(.125)
    b=b*(2./b.norm(dim=2,keepdim=True).clamp_min(2.))
    mass=prob.sum(-1,True)
    value=prob@values
    for _ in range(4):
        bank=(bank+.5*(b.transpose(1,2)@(value-(key@bank)*mass))).clamp(-1.,1.)
    return bank,reg+key.transpose(1,2)@(mass*key)


def contact(floor,layer,bank,reg,seen,past,head,check=False):
    # Same ARCHWAY read, spelling contacts, and release. Replace the write only.
    regular,words,details,kept,prime,marks,reading=prior.contact(
        floor,layer,bank,seen,past,head,"learn",check)
    addresses=seen[1][:,:,:ADDR]/8.
    after,cov=write(bank,reg,addresses,details[0],seen[1])
    if check:
        assert not reg.count_nonzero()and torch.equal(addresses,floor.activity(seen)[0])
        assert torch.allclose(after,regular,atol=2.e-6,rtol=1.e-6)
    assert cov.isfinite().all()
    return after,words,details,kept,prime,marks,reading,cov


class Talk(Original):
    @torch.no_grad()
    def say(self,lines,previous=None,limit=32,check=False):
        assert len(lines)==self.clock.buf.size(0) and 1<=limit<=256
        ck=self.clock
        net=self.net
        if previous is None:
            body=None
            bank=net.floor.initial(len(lines))
            past=bank.new_zeros(len(lines),64)
            reg=bank.new_zeros(len(lines),ADDR,ADDR)
        else:body,bank,past,reg=previous
        assert past.shape==(len(lines),64)
        prefix=[([0]if previous is None else [])+[1,*self.lex.ids(s),3]for s in lines]
        ck.current.zero_()
        _,state=ck.advance(prefix,body)
        start=freeze(state)
        features=tuple(x.to(state.device)for x in self.surface.lines(lines))
        layer=net.threader if "threader" in net else None
        after,(signals,mode),(_,_,query),kept,prime,marks,reading,cov=contact(net.floor,layer,bank,reg,features,past,net.archway,check)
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
        assert kept.isfinite().all() and kept.norm(dim=-1).max()<=1.0001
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
            unmasked=z.argmax(1)
            bad+=live&~self.allowed[unmasked]
            scored=z.masked_fill(~self.allowed,-torch.inf)
            best=scored.topk(2,1).values
            margin+=live&((best[:,0]-best[:,1])<=1.e-6)
            tok=scored.argmax(1)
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
        record["subject"]=freeze(kept)
        # Diagnostics go into the examiner record only, after free generation.
        # No answer class, reference spelling or index selects these 15 sites.
        top=(signals@net.relay.book.t()).topk(2,dim=-1)
        evidence=torch.where(top.values[:,:,0]>top.values[:,:,1],top.indices[:,:,0],-1)
        record["lexical"]=evidence.tolist()
        record["rowquery"]=[freeze(row)for row in query.cpu()]
        record["rowsubject"]=[freeze(row)for row in kept.cpu()]
        record.update(reading)
        record['register']=freeze(cov)
        return record,(state,after,kept,cov)
