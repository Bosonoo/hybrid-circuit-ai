"""V2PAD. A synthetic six-line owner pane with two visible launcher lights.

Ctrl is the amplitude of a lexical control contact. No desired output, text
or focus metadata enters the transition. A control changes the model only
when the applied physical line and a fresh picture have been observed.
"""
from typing import NamedTuple
import torch
import contract as io
from book_pad import TAB,ENTER,ESC
from typeset import Typeset,Sheet,identical,part,replace


class Writing(NamedTuple):
    circuit:tuple
    language:tuple
    piece:torch.Tensor
    offset:torch.Tensor
    used:torch.Tensor
    busy:torch.Tensor
    initiated:torch.Tensor
    accepted:torch.Tensor
    fault:torch.Tensor
    units:torch.Tensor
    parity:torch.Tensor
    ctrl:torch.Tensor


PHYSICAL=tuple(io.KEYS.index(name) for name in ("Tab","Enter","Esc"))


def optical(grey):
    # Four adjacent 4 by 4 blocks. Two intensity references are always
    # present with the status lamps. Works under opposite contrast polarities.
    patches=grey[:,1:5,40:56].reshape(-1,4,4,4).mean((1,3))
    base=patches[:,0:1]
    scale=patches[:,1:2]-base
    present=scale.abs()>.1
    values=2*(patches[:,2:]-base)/torch.where(present,scale,1.)-1.
    return torch.cat((present,values.clamp(-1.,1.)*present),1).float()


def special(piece):
    return (piece>=TAB)&(piece<=ESC)


def votes(out):
    score,index=out.float().softmax(-1).max(-1)
    return index,score


def key_lines(v,mod,piece,power,allowed,held):
    # Separate contacts for three ordinary keys. Force a release between
    # two edges. Never translate a verb or a string to a group of keys.
    ctl=special(piece)
    columns=piece.new_tensor(PHYSICAL)[(piece-TAB).clamp(0,2)]
    x=torch.zeros_like(v)
    down=allowed&~held
    x.scatter_(1,(columns+1)[:,None],(power*down.float())[:,None])
    x[:,0]=1.-power*down.float()
    return torch.where(ctl[:,None],x,v),torch.where(ctl[:,None],0.,mod)


class PadSheet(Typeset):
    contact_kind="pad"
    unit_limit=48
    reads_field=False

    def start_sheet(self,n):
        st=super().start_sheet(n)
        return Writing(*st,st.circuit.held.new_zeros(n))

    def begin_message(self,live,ix,cells,lights):
        # Only an observed glyph grid can cause the conversation to start.
        phrases=[]
        for row,active in zip(cells.tolist(),live.initiated[ix].tolist(),strict=True):
            text="".join(chr(x+32) for x in row[:row.index(95)])
            seq=self.codec.encode(text).ids
            phrases.append(([] if active else [0])+[1]+[x+8 for x in seq]+[3,2])
        bank=live.language
        choice=live.piece.clone()
        power=live.ctrl.clone()
        for n in sorted(set(map(len,phrases))):
            rows=[j for j,v in enumerate(phrases) if len(v)==n]
            index=ix[rows]
            packet=ix.new_tensor([phrases[j] for j in rows])
            eye=lights.new_zeros(len(index),n,3)
            eye[:,-1]=lights[index]
            logits,tail=self.lex(packet,part(bank,index),current=self.lex.project(eye))
            bank=replace(bank,tail,index)
            choice[index],power[index]=votes(logits[:,-1])
        return bank,choice,power

    def consume(self,state,piece,power,take,lights):
        ix=take.nonzero().flatten()
        if not len(ix):
            return state,piece,power
        current=self.lex.project(lights[ix,None]*special(piece[ix,None])[:,:,None])
        out,new=self.lex(piece[ix,None],part(state,ix),current=current)
        next_piece,strength=votes(out[:,0])
        return replace(state,new,ix),piece.index_copy(0,ix,next_piece),power.index_copy(0,ix,strength)

    def panes(self,obs):
        return obs,obs.pixels[:,0]

    def tick_sheet(self,obs,st,disconnect=False):
        obs,field_grey=self.panes(obs)
        grey=obs.pixels[:,0]
        n=len(grey)
        rows=torch.arange(n,device=grey.device)
        cur,t,p,motor,aim,legacy=self.page_currents(obs,st)
        owner=identical(grey[:,:8,16:24].flatten(1),self.type_mark)
        aligned=self.alignment(t)[:,0]>.9
        lights=optical(grey)
        ready=obs.fresh&owner&aligned
        begin=ready&~st.used&~st.busy&~st.fault
        state,piece,power=st.language,st.piece,st.ctrl
        data=rows.new_full((n,96),-1)
        start=begin.clone()
        if begin.any():
            light,ok=self.typeset_cells(grey[begin])
            data[begin]=light
            start[begin]=ok
            ix=start.nonzero().flatten()
            if len(ix):
                state,piece,power=self.begin_message(st,ix,data[ix],lights)
        started=st.initiated|start
        busy=st.busy|start
        used=(st.used|begin)&(owner|~obs.fresh|busy)
        fail=st.fault|(begin&~start)
        offset=torch.where(start,0,st.offset)
        units=torch.where(start,0,st.units)
        parity=torch.where(start,False,st.parity)
        # A physical edge alone does not assert that an application complied.
        ctl=special(piece)
        edge=obs.keys[:,:io.K]>st.circuit.held[:,3:3+io.K]
        columns=piece.new_tensor(PHYSICAL)[(piece-TAB).clamp(0,2)]
        acted=torch.where(ctl,edge[rows,columns],edge.any(1))
        receipt=busy&~start&(st.accepted|acted)
        pending=receipt&~ready
        confidence,seen=self.typeset_echo(grey)
        changed=(grey[:,8,0]-grey[:,8,1]).abs()>.025
        last=self.byte_contacts[piece,offset]
        witnessed=receipt&ready
        confirmed=witnessed&~ctl&(confidence>.998)&(seen==last)&(changed!=parity)
        parity=parity^confirmed
        fail=fail|(witnessed&~ctl&~confirmed)
        offset=offset+confirmed.long()
        through=(confirmed&(offset>=self.lengths[piece]))|(ctl&witnessed)
        state,piece,power=self.consume(state,piece,power,through,lights)
        # Only a new message or a physical navigation edge exposes another
        # field to the lexical path. Read it before making the next proposal.
        if self.reads_field:
            sample=start|(ctl&witnessed)
            parity=torch.where(sample,changed,parity)
            if sample.any():
                ix=sample.nonzero().flatten()
                state,piece,power=self.read_field(field_grey,state,piece,power,ix)
        offset=torch.where(through,0,offset)
        units=units+through.long()
        done=busy&~fail&(piece==3)
        state,_,_=self.consume(state,piece,power,done,lights)
        ctl=special(piece)
        fail=fail|(busy&~done&(((self.lengths[piece]==0)&~ctl)|(units>=self.unit_limit)))
        busy=busy&~fail&~done
        target=self.byte_contacts[piece,offset].clamp_min(0)
        voltage=self.type_glyph[target]
        emit=ready&busy&~pending
        if disconnect:
            emit=torch.zeros_like(emit)
        taps=torch.cat((t[:,:64]*(emit&~ctl)[:,None],voltage,t[:,192:]),1)
        logits=self.key_logits(cur.charges.v4,taps)
        finger=logits[:,:io.K+1].softmax(-1)
        mod=logits[:,io.K+1:].sigmoid()
        finger,mod=key_lines(finger,mod,piece,power,emit,obs.keys.bool().any(1))
        pressure=self.contact(cur.charges.v4,p.optical[:,32:]).sigmoid()
        y=io.Output(motor,aim,pressure,finger,mod,legacy)
        after=Writing(cur,state,piece,offset,used,busy,started,pending,fail,units,parity,power)
        record=dict(cells=data,owner=owner,focus=aligned,begin=start,ready=ready,done=done,
                    confirmed=confirmed,receipt=receipt,fault=fail,emit=emit,lights=lights,
                    control=ctl&busy,command=piece,strength=power)
        return y,after,record
