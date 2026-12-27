"""One numerical response. The only optional donor current is for a frozen diagnostic."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import bobbin_cell as cell
from seafold_read import Clock,pack,freeze


class Pulse(Clock):
    def __init__(self,model):
        self.current=torch.zeros(12,1,640,device="cuda")
        self.v=torch.zeros(12,640,device="cuda")
        super().__init__(model,"cuda")
        assert self.buf.shape==(12,28197)

    def step(self):
        start=0
        values=[]
        for group in self.layout:
            row=[]
            for n in group:
                row.append(self.buf[:,start:start+n].contiguous())
                start+=n
            values.append(tuple(row))
        assert start==self.buf.size(1)
        out,tail,v=cell.voltage(self.net,self.x,self.current,tuple(values))
        self.v.copy_(v[:,0])
        return torch.cat((out[:,0],pack(tail)),dim=1)


class Talk:
    def __init__(self,net,lex,s,arm):
        self.net=net
        self.lex=lex
        self.surface=s
        self.allowed=torch.tensor(lex.legal,device="cuda",dtype=torch.bool)
        assert self.allowed.shape==(4096,)and self.allowed[3]and not self.allowed[:3].any()
        assert arm in cell.ARMS
        self.arm=arm
        self.clock=Pulse(net.writer)
        # Check the exposed voltage survives capture and updates on replay.
        self.clock.x[:,0]=1
        self.clock.buf.copy_(pack(self.clock.init))
        expected=net.writer(self.clock.x,self.clock.init)
        r=cell.voltage(net.writer,self.clock.x,self.clock.current,self.clock.init)
        z=self.clock.one()
        assert torch.equal(z,torch.cat((expected[0][:,0],pack(expected[1])),1))
        assert torch.equal(self.clock.v,r[2][:,0])

        self.clock.current.fill_(.125)
        test=cell.voltage(net.writer,self.clock.x,self.clock.current,self.clock.init)
        assert not torch.equal(test[0],r[0])
        assert torch.equal(self.clock.one(),torch.cat((test[0][:,0],pack(test[1])),1))
        assert torch.equal(self.clock.v,test[2][:,0])
        self.clock.current.zero_()

    @torch.no_grad()
    def say(self,lines,previous=None,variant="normal",limit=128,alternate=None):
        assert len(lines)==self.clock.buf.size(0)and variant in cell.MODES and 1<=limit<=256
        assert (alternate is not None)==(variant=="switch")
        ck=self.clock
        net=self.net
        if previous is None:
            body=None
            bank=net.floor.initial(len(lines))
        else:body,bank=previous
        prefix=[([0]if previous is None else [])+[1,*self.lex.ids(s),3]for s in lines]
        ck.current.zero_()
        _,state=ck.advance(prefix,body)
        start=freeze(state)
        features=tuple(x.to(state.device)for x in self.surface.lines(lines))
        after,(signals,mode),(_,_,query)=cell.contact(net.floor,bank,features)
        assert torch.isfinite(mode).all()and after.abs().max()<=1.
        active=True
        drive=net.inlet(signals,features,self.arm)
        if variant=="switch":
            twin=tuple(x.to(state.device)for x in self.surface.lines(alternate))
            _,(other,_),_=cell.contact(net.floor,bank,twin)
            drive=net.inlet(other,twin,self.arm)
        elif variant=="cut":drive=torch.zeros_like(drive)
        elif variant=="sham":drive=drive.clone()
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
        for k in range(limit):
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
            if variant=="pulse":keep=torch.zeros_like(keep)
            ck.current.copy_((drive*keep[:,None]).unsqueeze(1))
            result=ck.one()
            state=torch.where(live[:,None],result[:,4096:],state)
            ck.buf.copy_(state)
            raw=result[:,:4096]
            ck.ticks+=1
            live&=tok!=3
            last=tok
            if not live.any():break
        assert finite and torch.isfinite(state).all()
        chosen,attempt,routes,solo=torch.stack(tape,-1).cpu().unbind(1)
        record=dict(tape=dict(start=start,end=freeze(state),ids=chosen.tolist(),bad=bad.tolist()),
                    marker=marker,drive=freeze(drive),input=freeze(query),signals=freeze(signals),bank=freeze(after),
                    routes=routes.tolist(),attempt=attempt.tolist(),solo=solo.tolist(),
                    ties=margin.tolist())
        return record,(state,after)
