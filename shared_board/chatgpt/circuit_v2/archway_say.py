"""ARCHWAY. Share one question sweep and compete for an end voltage in the original writer.

A new read can drive existing contacts. The relay still emits every piece.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archway_cell as switch
import marquetry_cell as subject
from archway_cell import nn,v,torch,F,ADDR
from brocade_cell import WIDTH,CHOICES
import treadle_cell as recent
from bobbin_say import Talk as Original,cell,freeze


def together(layer,obs):
    x,last,valid=obs
    features=x[:,:,switch.FEATURE:]
    units=(layer.site(features)+layer.bias(last)[:,None,:]).tanh()
    scores=layer.pointer(units).squeeze(-1).masked_fill(~valid,-1.e4)
    drives=layer.command(last)
    words=subject.enhance(torch.cat((drives[:,5:],scores),1),16.*x[:,:,switch.FEATURE-1],valid)
    local=words.softmax(1)[:,1:]
    chosen=(local[:,None]@features).squeeze(1)
    return drives[:,:5]+layer.detail(chosen),words


def contact(floor,layer,memory,seen,prior,head,method,check=False):
    # All versions read from the pre-turn state. The previous state stays intact.
    assert method in ("base","one","two","six","fixed","learn")
    if method=="base":return (*subject.contact(floor,layer,memory,seen,prior),{})
    a,prob,q,route=floor.activity(seen)
    x=subject.observe(seen,a,memory)
    obs=switch.sense(layer,x,seen[2])
    act,sites=together(layer,obs)
    if check:
        a0,b0=layer(x,seen[2])
        assert torch.allclose(act,a0,atol=1.e-5,rtol=1.e-5)and torch.allclose(sites,b0,atol=1.e-5,rtol=1.e-5)
    p=act.softmax(1)
    square=p.square()
    default=subject.POWER*((square[:,1:]-square[:,:1]).clamp_min(0.)@layer.line)
    y=sites.softmax(1)
    b=torch.cat((prior[:,None],a),1)
    goal=F.normalize((y[:,None]@b).squeeze(1),dim=-1,eps=1.e-5)
    coupling=(p[:,2:].amax(1,True)-p[:,:2].amax(1,True)).clamp_min(0.)
    target=q+coupling*(goal-q)
    kept=prior+coupling*(goal-prior)
    # A predicted command authorises use of the new path, never a supplied depth.
    drive,site,focus,chain,truth=switch.outcome(head,memory,a,obs)
    probs=drive.softmax(1)
    action=drive.argmax(1)
    hops,spent=switch.limits(drive,chain,truth,method)
    incoming=switch.select(chain,hops)
    present=hops>0
    ask=action.ge(2)
    through=present[:,None]
    key=torch.where(through,focus,target)
    kept=torch.where(through,focus,torch.where(action.eq(0)[:,None],kept,prior))
    # Label 1 of the inherited language relay is the end contact. Labels 7 and
    # 12 are the first spelling positions of the immediate and indirect sources.
    isnew=torch.stack((action.eq(1)|(ask&~present),torch.zeros_like(present),
                       action.eq(2)&present,action.eq(3)&present),dim=1)
    amplitude=(probs[:,1:].amax(1,True).square()-probs[:,:1].square()).clamp_min(0.)
    current=subject.POWER*amplitude*(isnew.float()@layer.line)
    prime=torch.where(action.eq(0)[:,None],default,current)
    mode=route+floor.evidence(memory,key,route)
    _,normal=floor.return_signal(memory,key,mode)
    use=incoming[:,ADDR:].view(len(key),v.COUNT,v.BITS)
    delta=torch.stack((normal[:,0],use),1)
    two=torch.where((action.eq(3)&present)[:,None,None,None],delta,normal)
    score=(a@key.unsqueeze(-1)).squeeze(-1)*12.
    center=score.masked_fill(~seen[2],-1.e4)
    item=(center.softmax(1).unsqueeze(1)@seen[1][:,:,ADDR:]).view(len(memory),1,v.COUNT,v.BITS)
    traces=torch.cat((item,two),1)[:,:,:WIDTH].reshape(len(memory),CHOICES,v.BITS)
    signals=F.normalize(traces,dim=-1,eps=.05)
    following=switch.write(memory,a,prob,seen[1])
    record=dict(decision=action.tolist(),target=site.argmax(1).tolist(),
        depth=hops.tolist(),work=spent.tolist(),pulse=freeze(drive),budget=freeze(truth))
    return following,(signals,mode),(prob,center,key),kept,prime,(p,y,coupling),record


class Talk(Original):
    @torch.no_grad()
    def say(self,lines,previous=None,limit=128,method='learn',check=False):
        assert len(lines)==self.clock.buf.size(0) and 1<=limit<=256
        ck=self.clock
        net=self.net
        if previous is None:
            body=None
            bank=net.floor.initial(len(lines))
            past=bank.new_zeros(len(lines),64)
        else:body,bank,past=previous
        assert past.shape==(len(lines),64)
        prefix=[([0]if previous is None else [])+[1,*self.lex.ids(s),3]for s in lines]
        ck.current.zero_()
        _,state=ck.advance(prefix,body)
        start=freeze(state)
        features=tuple(x.to(state.device)for x in self.surface.lines(lines))
        layer=net.threader if "threader" in net else None
        after,(signals,mode),(_,_,query),kept,prime,marks,reading=contact(net.floor,layer,bank,features,past,net.archway,method,check)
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
        return record,(state,after,kept)
