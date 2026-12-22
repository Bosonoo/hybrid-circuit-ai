"""GLANCEBACK. One writer with signed page and request contacts and the original hand."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carryonr_cell as parent
from carryonr_cell import (State,words,GAIN,THRESHOLD,line,read_page,level,CHARGE,
      comparison,preview,update,BANK,begin,protect,inhibit,deposit)
from inset_cell import sheets,ROWS,TOTAL
from turnpage_cell import handback

# Numeric levels in one communication group. Index 0-14 retain the earlier meanings.
CLASS=slice(15,18)
SOURCE=18
STALE=19
SEEK=20
ACTIVE=21
CUTOFF=.5
PULSE=40.


def accept(triple):
    return int(triple.argmax()) if float(triple.max())>=CUTOFF else 0


def serve(author,contact,bank,stage,record,typed,peek,view=None):
    ordinary,body,q=stage
    if view is not None:
        shown=sheets([author.pins.encode(view)])
        seen=contact.update(bank,shown,1,bank.new_ones(1))
        assert torch.equal(seen[:,:ROWS//2],bank[:,:ROWS//2])
        bank=seen
    if typed or peek:
        item=contact.attend(bank,q)
        if not typed:
            item=handback(item,contact.currents)
        gate=item.level.new_full((1,),PULSE)
        item=item._replace(enable=gate,release=gate*(-1. if typed else 1.))
        scores=contact.combine(ordinary,contact.currents(item),0)
        charge=(bank.flatten(1),item.value.flatten(1),item.enable[:,None],
                     item.release[:,None],item.level.gt(0.).float()[:,None])
        ready=body+(charge,)
    else:
        scores=ordinary
        initial=author.start(body)
        ready=body+((bank.flatten(1),*initial[-1][1:]),)
    return ready+((record,),(scores,))


class Desk(parent.Desk):
    def __init__(self,*args,word,mission,compare=False):
        super().__init__(*args)
        self.word=word
        self.mission=mission
        self.compare=compare

    def take(self,rgb,s):
        author=self.net.writer
        if s.choice==3:
            seen=read_page(self.w,rgb)
            if seen is None:
                return s._replace(closed=2)
            m=s.page.language
            ordinary,cue,record,bank=m[-1]
            typed=bool(s.light[ACTIVE])
            active=typed and int(s.light[SOURCE])==1
            # Only the verified pixels in Files refresh the paper contacts.
            updated=serve(author,self.word,bank,(ordinary,m[:-1],cue),record,
                          typed,not active,seen)
            dest=int(s.light[:3].argmax())
            assert dest in (0,1)
            return State(s.page._replace(language=updated),s.light,dest,0,True,3,s.light)
        assert s.choice<0
        raw=line(self.w,rgb,68)
        if raw is None or not len(raw):
            return s._replace(closed=2)
        text=bytes((raw+32).astype(np.uint8)).decode("ascii")
        ids=self.port.encode(raw)
        assert ids==author.reader.tokens(text)
        levels=(GAIN*(words(ids) @ self.route_weights)).softmax(-1)
        choice=int(levels.argmax()) if float(levels.max())>=THRESHOLD else 2
        fresh=not s.page.language
        if fresh:
            _,body=author.reader.net(torch.tensor([[0]]))
            record=begin()
        else:
            body=s.page.language[:-2]
            record=s.page.language[-1][0].clone()
        record,n=deposit(record,self.net.ions,text)
        record[0],record[2],record[3]=float(fresh),float(choice==0),0.
        record[CHARGE]=max(float(record[CHARGE]),self.stale.drive(ids))
        mark=float(record[1])
        x,stage=author.proposed(body,[text])
        # On a blank/unknown sheet leave the pre-existing blank calibration intact.
        old,_=level(x,self.pins,self.slope,mark)
        drive=float(old[0])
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
        # An original owner surface survives typing and intervening conversation.
        if fresh:
            bank=self.word.initial(1)
            bank=self.word.update(bank,sheets([author.pins.encode(raw)]),0,bank.new_ones(1))
        else:
            bank=s.page.language[-2][0].reshape(1,ROWS,TOTAL)
        role=(GAIN*(words(ids) @ self.mission)).softmax(-1)
        who=accept(role)
        stale=float(record[CHARGE])>0.
        request=bool(not fresh and choice==1 and who==1)
        paper=bool(not fresh and choice==1 and who==2 and not stale and bool(mark))
        # A matched comparison requires BOTH a paper cue and the old forecast.
        ask=bool(permit) if not (paper or request) else paper and (not self.compare or permit)
        take=choice!=2 and not self.deny and (self.mode=="forced" or ask)
        typed=bool(request or (paper and take))
        light=torch.cat((levels,levels.new_tensor([drive,float(old[0]),mark,float(fresh),
              similar,float(record[CHARGE]),float(effort),float(permit),
              float(prior),present,rotated,float(sham)]),role,
              levels.new_tensor([float(who),float(stale),float(ask),float(typed)])))
        assert len(light)==22
        if take:
            choice=3
            ordinary,body,cue=stage
            updated=body+((ordinary,cue,record,bank),)
        elif choice==2:
            initial=author.start(stage[1])
            updated=stage[1]+((bank.flatten(1),*initial[-1][1:]),(record,))
        else:
            updated=serve(author,self.word,bank,stage,record,typed,False)
        return State(s.page._replace(language=updated),light,choice,int(choice==2),
                     False,choice,light)
