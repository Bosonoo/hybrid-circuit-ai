"""V2.5 desk. Bind the writer's live request contact inside the PASTPAGE actor.

Policy inputs are the screen and the existing state. No experiment labels,
file contents, desired field, examination procedure or hand overrides here.
"""
import numpy as np
import torch
from liveink_cell import LiveDesk,SPAN
from paperkey_cell import (textof,line,words,GAIN,THRESHOLD,State,local,begin,pulse,unpack,
        optics,route,deposit,CHARGE,level,preview,comparison,BANK,update,inhibit,protect,
        sheets,ROWS,TOTAL,accept,pack,focus,serve,old,LANES)
import writeway_cell as first
import writewayr_cell as stream


class Desk(LiveDesk):
    def __init__(self,base,wire):
        assert type(base) is LiveDesk and isinstance(wire,(first.Ordered,stream.Current))
        self.__dict__.update(vars(base))
        self.wire=wire

    def present(self,author,body,text,ids,feature):
        base=GAIN*(feature @ self.route_weights)
        if isinstance(self.wire,first.Ordered):
            x,stage=author.proposed(body,[text])
            delta=self.wire.current(stage[1])
        else:
            # Different implementations of the inherited reader can process
            # the line in chunks. Observe its actual drive only for this call.
            pulses=[]
            with author.reader.net.goal.contacts.register_forward_hook(
                    lambda m,args,res:pulses.append(res)):
                x,stage=author.proposed(body,[text])
            front=torch.cat(pulses,dim=1)
            assert front.shape==(1,len(ids)+3,128)
            # Omit the inherited begin and two trailing channel markers.
            delta=self.wire.current(front[:,1:-2])
        assert tuple(delta.shape)==(1,3) and torch.isfinite(delta).all()
        return x,stage,(base+delta[0].to(base)).softmax(-1)

    def take(self,rgb,s):
        # Everything from this point mirrors liveink_cell.LiveDesk plus
        # paperkey_cell.Desk.take. Keep their Files branch unmodified.
        if s.choice==3:
            return super().take(rgb,s)
        assert s.choice<0
        if s.page.language:
            u=s.page.language
            r=u[-1][0]
            if r.numel()==self.net.dim+SPAN:
                assert r[self.net.dim]<0 and not r[self.net.dim+1:].any()
                s=s._replace(page=s.page._replace(language=u[:-1]+((r[:self.net.dim],),)))
        author=self.net.writer
        raw=line(self.w,rgb,68)
        if raw is None or not len(raw):
            return s._replace(closed=2)
        text=textof(raw)
        ids=self.port.encode(raw)
        assert ids==author.reader.tokens(text)
        feature=words(ids)
        fresh=not s.page.language
        if fresh:
            _,body=author.reader.net(torch.tensor([[0]]))
            record=begin()
            prev=pulse(self.slow)
        else:
            body=s.page.language[:-2]
            record,prev=unpack(s.page.language[-1][0],self.slow)
        history,p,v=self.slow.tick(*optics(author.pins,self.word.alphabet,raw),local.OWNER,prev)
        # Exactly one owner contact. Only the numeric return is new.
        x,stage,levels=self.present(author,body,text,ids,feature)
        choice=int(levels.argmax()) if float(levels.max())>=THRESHOLD else 2
        score=float(feature @ self.scope)
        use=choice==1 and (not self.permitted or score>0.)
        typed2,explicit,extra,access=route(p,v,use,self.cost_fit,self.blind)
        record,n=deposit(record,self.net.ions,text)
        record[0],record[2],record[3]=float(fresh),float(choice==0),0.
        record[CHARGE]=max(float(record[CHARGE]),self.stale.drive(ids))
        mark=float(record[1])
        base,_=level(x,self.pins,self.slope,mark)
        drive=float(base[0])
        similar=0.
        effort=0
        if mark and choice!=2:
            word,steps=preview(author,stage)
            active=comparison.signature(self.net.ions,[word])
            vals,sim=comparison.current(x.numpy(),record[BANK].numpy()[None],active,self.current)
            drive,similar,effort=float(vals[0]),float(sim[0]),steps
        prior=bool(update.permission([drive],[float(record[CHARGE])])[0])
        z=active[0] if effort else np.zeros(protect.rc.WIDTH)
        permit,present,rotated=inhibit(record,z,prior,n)
        sham=prior and rotated<protect.THRESHOLD
        if fresh:
            bank=self.word.initial(1)
            bank=self.word.update(bank,sheets([author.pins.encode(raw)]),0,bank.new_ones(1))
        else:
            bank=s.page.language[-2][0].reshape(1,ROWS,TOTAL)
        role=(GAIN*(feature @ self.mission)).softmax(-1)
        who=accept(role)
        stale=float(record[CHARGE])>0.
        request=bool(not fresh and choice==1 and who==1)
        paper=bool(not fresh and choice==1 and who==2 and not stale and bool(mark))
        earlier=bool(permit) if not (paper or request) else paper and (not self.compare or permit)
        ask=(explicit or extra) if typed2 else earlier
        take=choice!=2 and not self.deny and (self.mode=="forced" or ask)
        typed=bool(request or (paper and take))
        record=pack(record,history)
        light=torch.cat((levels,levels.new_tensor([drive,float(base[0]),mark,float(fresh),
              similar,float(record[CHARGE]),float(effort),float(permit),
              float(prior),present,rotated,float(sham)]),role,
              levels.new_tensor([float(who),float(stale),float(ask),float(typed),
                     float(extra),float(explicit),float(typed2),score,float(access),
                     float(v[0,:6].abs().mean()),float(earlier)]),p[0].double()))
        assert len(light)==LANES and (not typed2 or choice==1)
        if take:
            choice=3
            ordinary,body,cue=stage
            updated=body+((ordinary,cue,record,bank),)
        elif choice==2:
            initial=author.start(stage[1])
            updated=stage[1]+((bank.flatten(1),*initial[-1][1:]),(record,))
        elif typed2:
            updated=focus(author,self.word,bank,stage,record,v)
        else:
            updated=serve(author,self.word,bank,stage,record,typed,False)
        return State(s.page._replace(language=updated),light,choice,int(choice==2),
                     False,choice,light)
