"""CARRYONR. Preserve the bank while restricting inhibition to this owner turn."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydeskr_cell as original
from flydeskr_cell import (State,words,GAIN,THRESHOLD,line,commit,read_page,level,protect,
    BANK,CHARGE,comparison,update,preview,BASE,TOTAL,begin)


def deposit(record,ions,text):
    assert record.shape==(TOTAL,)
    bank=record[BASE:].numpy().reshape(protect.ROWS,-1)
    advanced,n=protect.advance(ions,bank,text)
    out=record.clone()
    out[BASE:]=torch.from_numpy(advanced.ravel())
    return out,min(protect.ROWS,n)


def inhibit(record,z,attempt,n):
    assert 0<=n<=protect.ROWS
    # Only the comparison sees this mask. No stored letter or memory changes.
    focus=record.clone()
    focus[BASE:BASE+(protect.ROWS-n)*protect.rc.WIDTH]=0.
    return original.inhibit(focus,z,attempt)


class Desk(original.Desk):
    def take(self,rgb,s):
        author=self.net.writer
        if s.choice==3:
            seen=read_page(self.w,rgb)
            if seen is None:
                return s._replace(closed=2)
            m=s.page.language
            ordinary,cue,record=m[-1]
            updated=commit(author,(ordinary,m[:-1],cue),seen,record)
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
        # A diagnostic contact can only change access to Files. The route and
        # all subsequent motion have to be produced by the same actor.
        take=choice!=2 and not self.deny and (self.mode=="forced" or permit)
        light=torch.cat((levels,levels.new_tensor([drive,float(old[0]),mark,float(fresh),
              similar,float(record[CHARGE]),float(effort),float(permit),
              float(prior),present,rotated,float(sham)])))
        if take:
            choice=3
            ordinary,body,cue=stage
            updated=body+((ordinary,cue,record),)
        elif choice==2:
            updated=author.start(stage[1])+((record,),)
        else:
            updated=commit(author,stage,None,record)
        return State(s.page._replace(language=updated),light,choice,int(choice==2),
                     False,choice,light)
