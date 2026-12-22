"""Read one marked surface, compare the first unspoken word and choose a route.

There is no simulator, case data, stored string or episode index in this module.
"""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inkwell_cell import (Ink,Transition,State,words,GAIN,THRESHOLD,line,commit,read_page)
from inkwellr_cell import receipt,level
import flyleaf_cell as comparison
import flyleafr_cell as update
from ribbon_port import RETURN

TOTAL=135
BANK=slice(4,69)
PHASE=slice(69,133)
ACTIVE=133
CHARGE=134


def begin():
    pulse=torch.zeros(TOTAL,dtype=torch.float64)
    pulse[BANK]=torch.from_numpy(comparison.charged(1)[0])
    pulse[PHASE]=1.
    pulse[CHARGE]=-1.
    return pulse


def letters(pulse,ions,visible):
    """BPE boundaries do not close words. Called after each echoed piece."""
    p=pulse.clone()
    v=p.numpy()
    z=v[PHASE]
    bank=v[BANK]
    for c in visible:
        k=comparison.rc.letter(c)
        if k>=0:
            z[:]=comparison.rc.propagate(ions,z,k)
            v[ACTIVE]=1.
        elif v[ACTIVE]:
            bank[:-1]+=bank[-1]*(z-bank[:-1])
            bank[-1]*=comparison.DROP
            z.fill(1.)
            v[ACTIVE]=0.
    return p


def visible(port,k):
    if k==3:
        return " "
    return "".join("\n" if n==RETURN else chr(32+int(n)) for n in port.output[k])


class Echo(Transition):
    def __init__(self,author):
        super().__init__(author)
        self.ions=comparison.rc.alphabet()

    def __call__(self,x,s):
        k=int(x[0,0])
        if k==2:
            return super().__call__(x,s)
        assert len(s[-1])==1 and tuple(s[-1][0].shape)==(TOTAL,)
        scores,m=self.writer.net(x,s[:-1])
        record=letters(s[-1][0],self.ions,visible(self.writer.port,k))
        return scores,m+((record,),)


def preview(author,stage):
    """One private greedy preview with no filler observations or clock advances."""
    v,state,_=stage
    assert tuple(v.shape)==(1,4096)
    ids=[]
    for step in range(1,comparison.LIMIT+1):
        k=int(v[0].float().masked_fill(~author.port.mask,-torch.inf).argmax())
        if k==3:
            break
        ids.append(k)
        if step<comparison.LIMIT:
            y,state=author.reader.net(torch.tensor([[k]]),state)
            v=y[:,0]
    return author.reader.decode(ids),step


class Desk(Ink):
    def __init__(self,root,seed,kind,author,weights,pins,slope,decision,charge,mode):
        super().__init__(root,seed,kind,author,weights,pins,mode=="deny")
        self.net=Echo(author)
        self.slope=slope
        self.current=decision
        self.stale=update.Charge(charge)
        assert mode in ("own","deny","forced")
        self.mode=mode

    def act(self,rgb,st):
        v,future=super().act(rgb,st)
        if not st.language or st.opening:
            return v,future
        old=st.language[-1][0]
        accepted=future.opening and np.array_equal(rgb[8,8],[10,117,86])
        if not accepted and (old[3] or not len(future.memory.expected)):
            return v,future
        # Preserve any same-tick change to the letter trace.
        record=future.language[-1][0].clone()
        record[3]=float(bool(record[3]) or len(future.memory.expected)>0)
        record[1]=receipt(old[1],old[2],record[3],accepted)
        return v,future._replace(language=future.language[:-1]+((record,),))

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
        assert record.shape==(TOTAL,)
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
        permit=bool(update.permission([drive],[float(record[CHARGE])])[0])
        # A diagnostic contact can only change access to Files. The route and
        # all subsequent motion have to be produced by the same actor.
        take=choice!=2 and not self.deny and (self.mode=="forced" or permit)
        light=torch.cat((levels,levels.new_tensor([drive,float(old[0]),mark,float(fresh),
              similar,float(record[CHARGE]),float(effort),float(permit)])))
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
