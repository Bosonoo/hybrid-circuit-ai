"""INSET. Same shared actor for observing the paper, answering and writing further."""
import torch
from inset_cell import ROWS,TOTAL,DIGITS,LINES,Reading,ascii_light,sheets
from refrain_run import decode_batch


class Writing:
    def __init__(self,reader,port,pins,field):
        self.reader=reader
        self.port=port
        self.pins=pins
        self.field=field
        self.decode=reader.decode

    @staticmethod
    def port_state(s,bank):
        n=len(bank)
        zero=bank.new_zeros
        return s+((bank.flatten(1),zero(n,DIGITS*LINES),zero(n,1),zero(n,1),zero(n,1)),)

    def start(self,s):
        return self.port_state(s,self.field.initial(len(s[0][0])))

    def see(self,state,lights,live):
        """Charge one document from render currents. No other part of an old file persists."""
        assert len(lights)==len(state[-1][0])
        eye=sheets([self.pins.encode(light) for light in lights])
        sheet=self.field.deposit(*eye)
        s=state[:-1]
        if live:
            data=[[2,*self.port.encode(line),3] for line in lights]
            s=self.reader.advance(data,s)[1]
        return self.port_state(s,sheet)

    def query(self,state,requests):
        s,bank=state[:-1],state[-1][0]
        visible=[ascii_light(q) for q in requests]
        cue=sheets([self.pins.encode(x) for x in visible]).x
        field=self.field.attend(bank.view(-1,ROWS,TOTAL),cue)
        next_text=[[1,*self.reader.tokens(q),3,2] for q in requests]
        ordinary,body=self.reader.advance(next_text,s)
        logits=self.field.combine(ordinary,self.field.currents(field),0)
        new=bank,field.value.flatten(1),field.enable[:,None],field.release[:,None],field.level[:,None].gt(0.).float()
        return logits,body+(new,)

    def net(self,ids,state):
        # Feed back exactly the piece the writer chose. The spelling voltage
        # train advances by one position, including through a word boundary.
        y,body=self.reader.net(ids,state[:-1])
        bank,word,enable,release,level=state[-1]
        active=word.view(-1,DIGITS,LINES)
        if not (enable>0.).any() or not level.ne(0).any():
            return y,body+((bank,word,enable,release,level),)
        current=Reading(active,None,enable[:,0],release[:,0],level[:,0])
        volts,_=self.field.currents(current)
        end=volts[:,0].softmax(-1)[:,3:4]
        # Propagate no further strength after a predicted stop.
        level=level*(1.-end)*ids.ne(3)
        shifted=torch.nn.functional.pad(active[:,1:],(0,0,0,1))
        level=level*shifted[:,0].ne(0).any(1,keepdim=True)
        current=Reading(shifted,None,enable[:,0],release[:,0],level[:,0])
        scores,amount=self.field.currents(current)
        out=self.field.combine(y[:,0],(scores,amount*level),0)
        return out[:,None],body+((bank,shifted.flatten(1),enable,release,level),)

    def say(self,state,questions,rng,cap):
        return decode_batch(self,self.query(state,questions),self.port.mask,rng,cap,True)
