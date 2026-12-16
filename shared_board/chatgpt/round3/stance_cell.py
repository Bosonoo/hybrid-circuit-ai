"""R3BOUND. Learned inhibitory current in the same word layer as the commands."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from glyph_cell import (Contacts,Response,Unit,WORDS,BANKS,SOUND,OCC,WIDTH,CELLS,hard,cosine,
                        letters,SILENT,TEACH,POINT,ASK,PLACE,DRAW)
from stance_lessons import vocabulary,HOLD

CODE="R3BOUND"
TAGS=tuple(f+k+s for s in "123" for f in "CG" for k in "IP")


class Stance(Contacts):
    def __init__(self,family,separate=True):
        super().__init__(family)
        self.connected=True
        self.separate=separate
        self.disconnect=False
        keys=vocabulary()
        self.vocabulary=torch.tensor(keys+[2**61])
        self.emb=nn.Embedding(len(keys)+1,24,padding_idx=0)
        w={"C":64,"G":41}[family]
        self.sense=Unit(family,64,w)
        self.emit=nn.Linear(w,28)
        with torch.no_grad():
            self.emb.weight.mul_(.23)

    def language(self,ids,flash,ink,occupied,bank):
        token=(ids*self.power).sum(-1)
        idx=torch.searchsorted(self.vocabulary,token)
        active=token.ne(0)
        idx=(idx+1)*(token==self.vocabulary[idx])
        z=self.emb(idx)
        x,common=z.chunk(2,-1)
        x=x.tanh()
        span=F.pad(x,(0,0,1,1))
        whole=(common*active[...,None]).sum(1).tanh()
        n=active.sum(1,keepdim=True).clamp_min(1)
        i=torch.arange(WORDS,device=ids.device)[None].expand_as(idx)
        unknown=idx.eq(0)&active
        flags=torch.stack((unknown,(ids!=0).float().mean(-1),i==0,i==n-1,
                   (i/n).clamp_max(1),((n-i-1)/n).clamp(0,1),
                   flash[:,None].expand_as(i),ink.amax((1,2))[:,None].expand_as(i),
                   occupied.amax(1)[:,None].expand_as(i),
                   (unknown.sum(1,keepdim=True)/3.).clamp_max(1.).expand_as(i)),dim=-1).float()
        # A word can send a test current without writing or triggering a
        # complete response. Six local voltages are returned to its filter.
        live=(occupied>1.e-5).float()
        match=cosine(letters(ids),bank)*live[:,None]
        first,second=match.topk(2,-1).values.unbind(-1)
        glow=(30.*(first-self.threshold[1].sigmoid())).sigmoid()*active
        near=F.pad(glow,(1,1))
        rate=(glow.sum(1,keepdim=True)/2.).clamp(0,1).expand_as(glow)
        feedback=torch.stack((first,second,glow,near[:,:-2],near[:,2:],rate),-1)
        if not self.connected:
            feedback=feedback*0.
        v=self.sense(torch.cat((span[:,:-2],x,span[:,2:],whole[:,None].expand_as(x),
                                 flags,feedback),-1))
        data=self.emit(v)
        pool,word,two=data[:,:,:3].unbind(-1)
        masked=lambda a:a.masked_fill(~active,-1.e4)
        p=masked(pool).softmax(-1)
        read=(p[:,:,None]*data[:,:,3:27]).sum(1)
        stop=masked(data[:,:,-1])
        # I has a direct inhibitory line even for an otherwise quiet word.
        # P takes the same weighted average that drives the other terminals.
        block=stop.amax(-1) if self.separate else (p*stop).sum(-1)
        return read[:,:6],read[:,6:].view(-1,2,CELLS),masked(word),masked(two),block

    def forward(self,old,ids,picture,sharp=False):
        letters_bank=old[:,:,:SOUND]
        photos=old[:,:,SOUND:OCC]
        occupied=old[:,:,OCC]
        ink,view,flash=self.observe(picture,sharp)
        logits,layout,one,two,signal=self.language(ids,flash,ink,occupied,letters_bank)
        mode=hard(logits) if sharp else logits.softmax(-1)
        refuse=(signal>0).float() if sharp else signal.sigmoid()
        if self.disconnect:
            refuse=refuse*0.
        mode=torch.cat((mode*(1-refuse[:,None]),refuse[:,None]),-1)
        space=hard(layout) if sharp else (2.*layout).softmax(-1)
        order=(two[:,:,None]+two[:,None,:]).masked_fill(~self.pair,-1.e4).flatten(1)
        order=(hard(order) if sharp else order.softmax(1)).reshape(-1,WORDS,WORDS)
        simple=hard(one) if sharp else one.softmax(1)
        read=torch.stack([simple,order.sum(-1),order.sum(-2)],1)
        speech=read @ letters(ids)
        # Image contacts participate both in a question and in the
        # competition to admit a first name or a correction.
        live=(occupied>1.e-5).float()
        seen=cosine(view[:,None],photos).squeeze(1)*live
        looking=self.competition(seen,0,sharp)*flash[:,None]
        fresh=self.threshold[0].sigmoid()-.0001*self.rank
        chosen=hard(torch.where(live.bool(),seen,fresh))
        permit=(live.sum(-1)<BANKS)|(seen.max(-1).values>self.threshold[0].sigmoid())
        admit=mode[:,TEACH]*flash*permit
        payload=F.pad(torch.cat((speech[:,0],view,torch.ones_like(flash[:,None])),1),(0,WIDTH-OCC-1))
        nxt=torch.lerp(old,payload[:,None],(admit[:,None]*chosen)[:,:,None])

        # Reverse direction, one name or an ordered pair of names.
        # Two independent matches may not drive the same location.
        by_name=self.competition(cosine(speech,letters_bank)*live[:,None],1,sharp)
        recalled=by_name @ photos
        heard=by_name @ letters_bank
        first,a,b=by_name.unbind(1)
        paired=(a.sum(1)*b.sum(1)-(a*b).sum(1)).clamp(0.,1.)
        loc=self.competition(cosine(recalled[:,:1],ink).squeeze(1),2,sharp)
        point=mode[:,POINT,None]*loc*first.sum(1,keepdim=True)
        single=mode[:,DRAW]*first.sum(1)
        double=mode[:,PLACE]*paired
        paint=single+double
        # The choice of which cells the two voltages drive is learned
        # from requested ink. The windows have no relation labels.
        one_field=space[:,0,:,None]*recalled[:,0,None]
        two_field=space.transpose(1,2) @ recalled[:,1:]
        field=mode[:,DRAW,None,None]*one_field+double[:,None,None]*two_field
        name=(looking[:,None] @ letters_bank).squeeze(1)
        sound=(admit[:,None]*speech[:,0]+mode[:,ASK,None]*name+
               (mode[:,POINT]*loc.sum(-1)+mode[:,DRAW])[:,None]*heard[:,0]+
               double[:,None]*heard[:,1])
        passive=mode[:,SILENT]
        known=admit+mode[:,ASK]*looking.sum(1)+point.sum(1)+paint
        unknown=(1.-passive-known-refuse).clamp(0,1)
        outcome=Response(passive,unknown,sound,point,paint,field,admit,mode,
                         torch.stack((one,two),1),chosen,by_name,speech,looking)
        return nxt,outcome
