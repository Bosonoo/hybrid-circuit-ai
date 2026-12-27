"""DISTAFF. Keep the object current. Vary the new purpose while the writer speaks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import distaff_cell as dc
import bobbin_say as parent
from bobbin_say import cell,freeze

MODES=("normal","sham","erase","exchange","strong","opening")


class Talk(parent.Talk):
    def __init__(self,net,lex,s,arm):
        assert arm in dc.ARMS
        super().__init__(net,lex,s,"focus")
        self.duration=arm

    @torch.no_grad()
    def say(self,lines,previous=None,variant="normal",limit=128,alternate=None):
        assert len(lines)==self.clock.buf.size(0)and variant in MODES and 1<=limit<=256
        assert (alternate is not None)==(variant=="exchange")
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
        ordinary,drive,intent,level=net.inlet.fields(signals,features,self.arm)
        if variant=="exchange":
            # Replace only the purpose current. Keep the recipient's owner text,
            # actor, place, object, addresses, permission logits and old history.
            donor=tuple(x.to(state.device)for x in self.surface.lines(alternate))
            other,gate=net.inlet.purpose(*dc.features(donor))
            drive=(ordinary+net.inlet.more(other,gate)).clamp(-1.,1.)
        elif variant=="strong":
            drive=(ordinary+net.inlet.more(intent,torch.full_like(level,30.))).clamp(-1.,1.)
        elif variant=="erase":drive=ordinary
        elif variant=="sham":drive=drive.clone()
        ongoing=ordinary if self.duration=="pulse"or variant=="opening"else drive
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
            ck.current.copy_((ongoing*keep[:,None]).unsqueeze(1))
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
                    marker=marker,drive=freeze(drive),ongoing=freeze(ongoing),
                    intent=freeze(intent),level=freeze(level),base=freeze(ordinary),input=freeze(query),signals=freeze(signals),bank=freeze(after),
                    routes=routes.tolist(),attempt=attempt.tolist(),solo=solo.tolist(),
                    ties=margin.tolist())
        return record,(state,after)
