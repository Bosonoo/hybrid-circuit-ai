"""PAPERKEY. Coupled owner and display sensing on the inherited recurrent state.

One owner edge advances all lexical rows once. Numeric language state travels
unchanged in the motor loop until the next echo or observation. No examiner inputs.
"""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import glanceback_cell as old
import sourcebook_cell as local
import pagecall_cell as cost
from inset_cell import sheets,Reading,DIGITS,LINES,ROWS,TOTAL
from flydeskr_cell import Echo as Prior, TOTAL as EARLIER
from glanceback_cell import (State,line,words,GAIN,THRESHOLD,begin,deposit,CHARGE,level,
       preview,comparison,BANK,update,protect,inhibit,accept,serve,read_page)
LETTERS=6*local.CODE
COLS=LETTERS+DIGITS*LINES
# The previous 22 decision measurements keep their original addresses.
EXTRA=22
EXPLICIT=23
ARMED=24
SCOPE=25
SOURCE=26
ENERGY=27
OLD=28
PATH=29
LANES=PATH+6


def textof(raw):
    return bytes((raw+32).astype(np.uint8)).decode("ascii")


def optics(pins,alphabet,raw):
    sheet=pins.encode(raw)
    signal,value=local.surface(textof(raw))
    a=sheet.pieces[:local.LIMIT]
    pieces=alphabet[a]*a.ne(0).unsqueeze(-1)
    assert np.array_equal(signal[:,-1]>0.,a[:,0].numpy()>0)
    charge=torch.cat((torch.from_numpy(value),pieces.flatten(1)),1)
    return torch.from_numpy(signal)[None],charge[None]


def pulse(slow):
    # A single empty self edge for an older state which has no new rows.
    s=slow.empty(1,COLS)
    x=s.volts.new_zeros(1,local.LIMIT,local.DIM)
    y=s.volts.new_zeros(1,local.LIMIT,COLS)
    return slow.tick(x,y,local.SELF,s)[0]


def pack(record,state):
    assert record.shape==(EARLIER,) and state.values.shape==(1,local.ROWS,COLS)
    return torch.cat((record,state.volts.flatten().double(),state.values.flatten().double()))


def unpack(record,slow):
    if record.numel()==EARLIER:
        return record.clone(),pulse(slow)
    assert record.shape==(EARLIER+slow.width+local.ROWS*COLS,)
    z=record[EARLIER:].float()
    return record[:EARLIER].clone(),local.State(z[:slow.width][None],z[slow.width:].view(1,local.ROWS,COLS))


def route(p,v,permit,weights,blind):
    access=int(local.Cell.route(p)[0])
    typed=bool(permit and access!=0)
    required=typed and access==1
    extra=typed and not blind and bool(cost.request(p,v,weights,"joint")[0])
    assert not (extra and required)
    return typed,required,extra,access


def focus(author,contact,bank,stage,record,value,view=None):
    ordinary,body,cue=stage
    if view is not None:
        updated=contact.update(bank,sheets([author.pins.encode(view)]),1,bank.new_ones(1))
        assert torch.equal(updated[:,:ROWS//2],bank[:,:ROWS//2])
        bank=updated
    # The same current field and the same 4096 competing outputs as in GLANCEBACK.
    spelling=value[:,LETTERS:].reshape(1,DIGITS,LINES)
    level=value[:,:6].abs().mean(1)
    gate=level.new_full((1,),old.PULSE)
    item=Reading(spelling,level[:,None],gate,-gate,level)
    scores=contact.combine(ordinary,contact.currents(item),0)
    charge=(bank.flatten(1),spelling.flatten(1),gate[:,None],-gate[:,None],level.gt(0).float()[:,None])
    return body+(charge,(record,),(scores,))


class Echo(Prior):
    def __call__(self,x,s):
        if int(x[0,0])==2:
            return super().__call__(x,s)
        record=s[-1][0]
        y,m=super().__call__(x,s[:-1]+((record[:EARLIER],),))
        return y,m[:-1]+((torch.cat((m[-1][0],record[EARLIER:])),),)


class Desk(old.Desk):
    def __init__(self,source,slow,cost_fit,weights,permitted=True,blind=False):
        self.__dict__.update(vars(source))
        self.net=Echo(source.net.writer)
        self.slow=slow
        self.cost_fit=cost_fit
        self.scope=weights
        self.permitted=permitted
        self.blind=blind

    def take(self,rgb,s):
        author=self.net.writer
        if s.choice==3:
            seen=read_page(self.w,rgb)
            if seen is None:
                return s._replace(closed=2)
            m=s.page.language
            ordinary,cue,record,bank=m[-1]
            stage=ordinary,m[:-1],cue
            if bool(s.light[ARMED]):
                present=self.slow.inspect(*optics(author.pins,self.word.alphabet,seen))
                updated=focus(author,self.word,bank,stage,record,present,seen)
            else:
                typed=bool(s.light[old.ACTIVE])
                active=typed and int(s.light[old.SOURCE])==1
                updated=serve(author,self.word,bank,stage,record,typed,not active,seen)
            dest=int(s.light[:3].argmax())
            assert dest in (0,1)
            return State(s.page._replace(language=updated),s.light,dest,0,True,3,s.light)
        assert s.choice<0
        raw=line(self.w,rgb,68)
        if raw is None or not len(raw):
            return s._replace(closed=2)
        text=textof(raw)
        ids=self.port.encode(raw)
        assert ids==author.reader.tokens(text)
        feature=words(ids)
        levels=(GAIN*(feature @ self.route_weights)).softmax(-1)
        choice=int(levels.argmax()) if float(levels.max())>=THRESHOLD else 2
        fresh=not s.page.language
        if fresh:
            _,body=author.reader.net(torch.tensor([[0]]))
            record=begin()
            prev=pulse(self.slow)
        else:
            body=s.page.language[:-2]
            record,prev=unpack(s.page.language[-1][0],self.slow)
        history,p,v=self.slow.tick(*optics(author.pins,self.word.alphabet,raw),local.OWNER,prev)
        score=float(feature @ self.scope)
        use=choice==1 and (not self.permitted or score>0.)
        typed2,explicit,extra,access=route(p,v,use,self.cost_fit,self.blind)
        record,n=deposit(record,self.net.ions,text)
        record[0],record[2],record[3]=float(fresh),float(choice==0),0.
        record[CHARGE]=max(float(record[CHARGE]),self.stale.drive(ids))
        mark=float(record[1])
        x,stage=author.proposed(body,[text])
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
