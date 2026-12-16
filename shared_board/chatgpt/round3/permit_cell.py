"""R3PORTR. Competing responses over the whole instruction drive one hand."""
from pathlib import Path
import os
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from port_cell import (Port,LocalTrip,DEFAULT,Player,weights,fitted,motor,identity,
                       ARCHIVE,TAGS,checksum,Repeated,digest,CHARGE,letters,cosine,
                       SOUND,OCC,HOLD,hard)
from fork_world import READ,REPLACE,GO,DRAW,STAY
from fork_eval import trained
from weave_cell import Potentials

CODE="R3PORTR"
SALTS=(236833,767917)
BLIND_CODE="R3PORTB"
BLIND_SALTS=(193717,293629)


class Permit(Port):
    def __init__(self,tag,*args):
        super().__init__(tag,*args)
        self.provenance=checksum(self.plate)
        # The previous parsing weights have no path to the rest of the model.
        del self.plate.emb,self.plate.cell,self.plate.vote
        self.plate.policy=trained(tag[0]+"IC"+tag[1],self.dev)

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
        policy=self.plate.policy
        active=hit.ne(0)
        cmd=policy(ids,active,policy.lookup(ids)).argmax(-1)
        write=cmd.eq(REPLACE)&active.sum(-1).eq(1)
        live=hit[...,None].eq(torch.arange(1,7,device=self.dev)).any(1).float()
        a=Potentials(self.plate.locate(code[:,None]),write[:,None].float(),
                     cmd.ge(READ)[:,None].float(),live[:,None] @ photos)
        return a,photos,hit,cmd,live

    def connect(self,st,idx,ids,rgb,data,proposal,out):
        a,photos,hit,cmd,live=self.currents(ids,data)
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
        # Keep original placement response and camera contacts.
        # No text replacement or word rule conveys a request to the hand.
        _,layout,_,_,_=self.sight.language(ids,flash,ink,data[:,:,OCC],words)
        image=heard[:,None] @ photos
        located=self.sight.competition(cosine(image,ink).squeeze(1),2,True)
        named=hit.gt(0).any(-1)
        speak=ask&~named
        take=speak&heard.sum(1).gt(.5)
        point=cmd.eq(GO)[:,None].float()*take[:,None]*located
        paint=cmd.eq(DRAW).float()*take
        field=hard(layout[:,0])[:,:,None]*paint[:,None,None]*image
        # A strong new write can echo the name back over the same mouth.
        acoustic=speak[:,None]*heard+commit[:,None]*live
        sound=(acoustic[:,None] @ words).squeeze(1)
        mode=torch.where(cmd==STAY,HOLD,cmd)
        via=mode[:,None].eq(torch.arange(out.mode.shape[1],device=self.dev)).float()
        extra=dict(mode=via,passive=0.*out.passive,unknown=(1.-acoustic.sum(1)).clamp(0,1),
                   sound=sound,point=point,paint=paint,field=field,update=0.*out.update,
                   heard=torch.cat((heard[:,None],out.heard[:,1:]),1))
        def select(x,y):
            return torch.where(enabled.view(-1,*([1]*(x.ndim-1))),x,y)
        mixed=out._replace(**{key:select(val,getattr(out,key)) for key,val in extra.items()})
        return select(data,proposal),mixed,enabled

class Companion(LocalTrip):
    core=Permit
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
                        choice=self.model.provenance,policy=checksum(self.model.plate.policy))
        checks=[ARCHIVE,tag,str(batch),self.layer,*self.parts.values()]
        self.identity=digest(".".join(checks).encode())
        self.clear()
        self.size=sum(x.nbytes for x in self.all_numeric())
