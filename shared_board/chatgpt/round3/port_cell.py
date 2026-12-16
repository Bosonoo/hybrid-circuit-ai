"""R3PORT. One state from named design choices through speech, motion and ink."""
from pathlib import Path
import os
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from quiet_cell import (Local,LocalTrip,DEFAULT,Player,weights,fitted,motor,identity,
                        ARCHIVE,TAGS,checksum,Repeated,digest,PATTERN,VOLT)
from stance_runtime import (VOICE,INK,OCC,REST,Slow,encode,HOLD)
from glyph_cell import SOUND,POINT,DRAW,hard,cosine,letters
from glyph_words import name_code
from weave_exam import trained
from folio_words import vocab

CODE="R3PORT"
CHARGE=VOLT+1
SALTS=(790133,269117)


class Port(Local):
    def __init__(self,tag,dev,n,source,sight,stylus):
        super().__init__(tag,dev,n,source,sight,stylus)
        self.plate=trained(tag[0]+"W"+tag[1],dev)
        self.contacts=name_code(list(vocab())).to(dev)
        self.letters=letters(self.contacts)

    def initial(self,n):
        state=super().initial(n)
        # Centre signed optical codes between the rails at one half.
        return (*state,self.plate.start(n)+.5)

    def step(self,x,state,extras=None):
        if len(state)<=CHARGE:
            return super().step(x,state,extras)
        out,base,note=super().step(x,state[:CHARGE],extras)
        return out,(*base,*state[CHARGE:]),note

    def currents(self,ids,data):
        # Exact word current from the live letter cells. No outside names.
        charge=letters(ids)
        count=charge.sum(-1,keepdim=True)
        bank=data[:,:,:SOUND]
        same=(charge @ bank.transpose(1,2)==count)&(bank.sum(-1)[:,None]==count)
        match=same&data[:,None,:,OCC].gt(.5)&count.gt(0)
        hit=(match.long().argmax(-1)+1)*match.sum(-1).eq(1)
        # Ordinary vocabulary and one unknown terminal agree with practice.
        word=(charge @ self.letters.T==count)&(self.letters.sum(-1)==count)
        code=torch.where(word.any(-1),word.long().argmax(-1)+2,count.squeeze(-1).gt(0).long())
        photos=self.plate.encode_photos(data[:,:,SOUND:OCC])
        a=self.plate.parse(code[:,None],hit[:,None],photos)
        return a,photos,hit

    def recall(self,a,photos,prev,hit):
        new,scores=self.plate.stream(prev,a,photos)
        return new,hard(scores[:,0])[:,:-1],a.ask[:,0]>.5,a.write[:,0]>.5

    def connect(self,st,idx,ids,rgb,data,proposal,out):
        a,photos,hit=self.currents(ids,data)
        enabled=a.place[:,0].sum(1).gt(.5)
        # Keep the old eye and speech currents untouched on all other tasks.
        if not enabled.any():
            return proposal,out,enabled
        old=(st[CHARGE].index_select(0,idx)-.5)*2.
        new,heard,ask,commit=self.recall(a,photos,old,hit)
        st[CHARGE].index_copy_(0,idx,new*.5+.5)
        words=data[:,:,:SOUND]
        photos=data[:,:,SOUND:OCC]
        ink,_,flash=self.sight.observe(rgb,True)
        # Existing command, inhibition, placement and camera contacts.
        # No text replacement or word rule conveys a request to the hand.
        _,layout,_,_,_=self.sight.language(ids,flash,ink,data[:,:,OCC],words)
        image=heard[:,None] @ photos
        located=self.sight.competition(cosine(image,ink).squeeze(1),2,True)
        named=hit.gt(0).any(-1)
        speak=ask&~named
        take=speak&heard.sum(1).gt(.5)
        point=out.mode[:,POINT,None]*take[:,None]*located
        paint=out.mode[:,DRAW]*take
        field=hard(layout[:,0])[:,:,None]*paint[:,None,None]*image
        # A strong new write can echo the name back over the same mouth.
        live=hit[...,None].eq(torch.arange(1,7,device=self.dev)).any(1).float()
        acoustic=speak[:,None]*heard+commit[:,None]*live
        sound=(acoustic[:,None] @ words).squeeze(1)
        extra=dict(passive=0.*out.passive,unknown=(1.-acoustic.sum(1)).clamp(0,1),
                   sound=sound,point=point,paint=paint,field=field,update=0.*out.update,
                   heard=torch.cat((heard[:,None],out.heard[:,1:]),1))
        def select(x,y):
            return torch.where(enabled.view(-1,*([1]*(x.ndim-1))),x,y)
        mixed=out._replace(**{key:select(val,getattr(out,key)) for key,val in extra.items()})
        return select(data,proposal),mixed,enabled

    def admit(self,st,idx,raw,rgb):
        data=st[INK].index_select(0,idx)
        ids=encode(raw).to(self.dev)
        nxt,result=self.sight(data,ids,rgb,sharp=True)
        nxt,result,choice=self.connect(st,idx,ids,rgb,data,nxt,result)
        st[INK].index_copy_(0,idx,nxt)
        # An active frame or a previously charged visual group is the
        # physical supply for the visual request branch.
        lit=rgb.amax((1,2,3)).gt(0) | data[:,:,OCC].amax(1).gt(0)
        held=result.mode[:,HOLD].gt(.5)
        visual=held | choice | (lit & result.passive.lt(.5))
        st[VOICE].index_copy_(0,idx,visual)
        rows,others=torch.where(visual)[0],torch.where(~visual)[0]
        code=torch.full_like(idx,REST)
        lines=[self.neutral]*len(idx)
        if len(others):
            keep=others.tolist()
            phrases,answer=Slow.listen(self,st,idx[others],[raw[i] for i in keep])
            for j,q in zip(keep,phrases,strict=True):
                lines[j]=q
            code[others]=answer
        if len(rows):
            ids=idx[rows]
            st[9][ids]=REST
            st[6].view(-1,8,6144)[ids,REST]=.5
            sound=result.sound[rows]
            st[13][ids,REST]=sound.view(-1,14,54)
            st[14][ids]=sound.amax(1)>.5
            st[15][ids]=len(self.neutral)+7
            st[16][ids]=1.
            st[17][ids]=0.
            st[18][ids]=0.
        return lines,code,visual,result


class Companion(LocalTrip):
    core=Port
    series=CODE

    @torch.inference_mode()
    def __init__(self,tag=DEFAULT,batch=1,dev="cpu",source=None):
        if tag not in TAGS or not 1<=batch<=128:
            raise ValueError("Unknown circuit or session size.")
        self.tag,self.batch,self.layer,self.dev=tag,batch,self.series,dev
        if source is None:
            source=weights(int(tag[1]),Path(os.environ.get(
                "CIRCUIT_NETS",Path.home()/"Downloads/v1_run3_nets.tar")))
        sight=Repeated(tag[0]).to(dev)
        sight.load_state_dict(fitted(tag[0]+"I"+tag[1],dev).state_dict())
        sight.eval().requires_grad_(False)
        hand=motor(tag[0]+"PE"+tag[1],dev)
        self.model=self.core(tag,dev,batch,source,sight,hand)
        self.stream=Player(self.model,batch)
        self.parts=dict(**identity(self.model),field=checksum(self.model.line),
                        choice=checksum(self.model.plate))
        checks=[ARCHIVE,tag,str(batch),self.layer,*self.parts.values()]
        self.identity=digest(".".join(checks).encode())
        self.clear()
        self.size=sum(x.nbytes for x in self.all_numeric())
