"""Optically grounded clarification and delayed response inside Page.

This local extension keeps the pre-existing Page rollout executable. No
answer characters, class labels, grammar strings, button targets or event
names occur here. Extra internal charges pass back through the same tick.
"""
from collections import namedtuple
import torch
from torch import nn
import torch.nn.functional as F

from core import VOCAB
import contract as io
import clocked
from page import Page,Packet,header,current,CELLS,PaperState
from speak_light import Voice,NEURONS
from weave import M


TRACE=128
RANK=6
FIELDS=dict(word=M,past=1,line=TRACE,pigment=4,noun=4,offer=4,
            consent=1,mode=2,voice=NEURONS)
Talk=namedtuple("Talk",FIELDS)


def fresh(x):
    return Talk(*(x.new_zeros(len(x),n) for n in FIELDS.values()))


def transmit(h,z,enable):
    return torch.where(enable,z,h)


def charges(model,r,symbol,read):
    sign=symbol @ model.spelling_signs
    letter=(symbol @ model.spelling_active)>.5
    previous=r.past>.5
    end=read&~letter
    closing=end&previous
    word=torch.where(previous,torch.roll(r.word,37,1),1.)*sign
    measured=model.recognise(F.normalize(r.word,dim=1))
    colour=measured[:,:1]>.8
    noun=((measured[:,8:12]-.8)*6.).clamp(0.,1.)
    shape=noun.amax(1,keepdim=True)>.5
    pigment=torch.cat((colour,measured[:,1:4]),1)
    token=torch.where(colour,model.turn_roles[0],
                      torch.where(shape,model.turn_roles[1],r.word[:,:TRACE]))
    stimulus=sign[:,:TRACE]+torch.where(previous,token,0.)
    line=.99*torch.roll(r.line,9,1)+.01*stimulus
    return r._replace(word=transmit(r.word,word,read&letter),
            past=transmit(r.past,letter.float(),read),
            line=transmit(r.line,line,end),
            pigment=transmit(r.pigment,pigment,closing&colour),
            noun=transmit(r.noun,noun,closing&shape))


def confidence(trace,basis):
    v=trace @ basis.flatten(0,1).T
    restored=(v.view(-1,4,RANK,1)*basis[None]).sum(2)
    distance=(trace[:,None]-restored).norm(dim=2)
    allowed=(distance<=.020)&(trace.norm(dim=1,keepdim=True)>.03)
    return allowed&(allowed.sum(1,keepdim=True)==1),distance


class Recital(Page):
    def __init__(self,seed):
        super().__init__(seed)
        self.voice=Voice()
        self.turn_basis=nn.Parameter(torch.zeros(4,RANK,TRACE),requires_grad=False)
        self.turn_roles=nn.Parameter(torch.zeros(2,TRACE),requires_grad=False)

    def discuss(self,st,encoded,read,begin,feedback,back,page):
        wait=st.pause
        r=wait.talk
        in_question=wait.pending>.5
        closing=wait.report>.5
        local=page&(in_question|closing)
        # Clear only the live utterance on page disappearance. The offered
        # spectrum and the decision persist independently of the scanner.
        r=Talk(*(z if k in ("offer","consent") else z*local for k,z in zip(FIELDS,r,strict=True)))
        r=charges(self,r,encoded[:,:VOCAB],read&local)
        groups,_=confidence(r.line,self.turn_basis)
        question,yes,no,report=groups.split(1,1)
        # Both noun traces must match. A new question cancels prior assent.
        same=(r.noun*st.arm.features[:,4:]).sum(1,keepdim=True)>.8
        opened=begin&in_question&local
        asking=opened&question&same&(r.pigment[:,:1]>.5)
        telling=begin&closing&local&report&(wait.used[:,:1]>.5)
        choice=(yes.float()-no.float())*(r.offer[:,:1]>.5)
        offer=transmit(r.offer,r.pigment,asking)
        decision=transmit(r.consent,choice,opened)
        mode=transmit(r.mode,torch.cat((asking,telling),1).float(),begin)
        rgb=torch.where(in_question,offer[:,1:],wait.used[:,1:])
        speaking=mode.sum(1,keepdim=True)>.5
        # Onsets initialise the speaking population. Current flows again
        # only after a measured key-down edge from the returned body.
        start=self.voice(0.*r.voice,mode,rgb,0.*back)
        v=transmit(r.voice,start,begin&speaking)
        reply=torch.where(speaking,current(self.voice.outlet(v)),self.zero_rail)
        advanced=self.voice(v,mode,rgb,current(back))
        v=transmit(v,advanced,feedback&speaking)
        r=r._replace(offer=offer,consent=decision,mode=mode,voice=v)
        return local,r,reply

    # Page.tick with the conditional conductance at the speech contact,
    # the legacy write-enable mask and the internal return currents.
    def tick(self,obs,st,text=None,valid=None,cut=False):
        # Sample the visual scene once. Retain original hand-centered
        # detail and the paired current from each peripheral peak.
        page=header(obs.pixels)[:,None]
        eye=st.retina._replace(gaze=self.scan_select(st.retina,page,st))
        packet,eye_next=self.retina.sample(obs,eye)
        t=self.currents(obs,packet,st)
        sense=self.retina.project_packet(packet)
        cues=packet.optical[:,32:]
        if cut:
            t=t*0.
            sense=sense*0.
            cues=cues*0.
        f=self.alignment(t)
        supported=(f>.9)&page
        here=supported&obs.fresh[:,None]
        entering=here&(st.spent<.5)&(st.speak<.5)
        energy=self.read(t[:,64:192])
        encoded=current(energy)
        terminator=encoded[:,VOCAB:]>.5
        read=entering&~terminator
        begin=entering&terminator
        speaking=page&((st.speak>.5)|begin)
        reply=current(st.contact.vo*self.core.cfb.beta.float())
        # A physical down edge, not the prediction, is the feedback.
        pressed=((obs.keys[:,:io.K]>st.held[:,3:3+io.K]).any(1,keepdim=True))
        back=self.key_read(obs.keys)
        feedback=pressed&(st.speak>.5)&(back.amax(1,keepdim=True)>0.)
        # Only the hypothesis and report contacts change this page's
        # language clock. Ordinary screens still use the legacy rail.
        local,talk,proposal=self.discuss(st,encoded,read,begin,feedback,back,page)
        reply=torch.where(local,proposal,reply)
        stop=here&speaking&(reply[:,:1]>.5)&~feedback
        emit=here&speaking&~stop
        inlet=torch.where(feedback,back,torch.where(stop,self.zero_rail,encoded[:,:VOCAB]))
        on=(read|feedback|stop)&~local
        if text is not None:
            assert valid.shape==text.shape==(len(obs.cursor),1)
            inlet=torch.where(valid,F.one_hot(text[:,0],VOCAB).float(),inlet)
            on=on|valid

        # Same V2N and V2BK tick, with the visual rail as an internal port.
        q=self.fast(st.charges,on)
        sampled=clocked.connect(on,st.contact,clocked.sample(q))
        q=q._replace(**sampled._asdict())
        new,logits,top=self.core(sense[:,None],q,inlet[:,None],on)
        new=self.restore(st.charges,new,on)
        retained=clocked.connect(on,clocked.sample(new),st.contact)
        motor=self.mouse(2.*top[:,0]-1.)
        aim=motor[:,5:].tanh()
        scan=torch.where(page,torch.where(read,F.pad(st.scan[:,:-1],(1,0)),st.scan),
                         F.pad(st.scan[:,:1]*0.+1.,(0,CELLS-1)))
        gaze=(st.retina.gaze+24.*aim).clamp(0.,127.)
        eye_next=eye_next._replace(gaze=torch.where(page,scan @ self.row_pos,gaze))
        out_hand=self.contact(new.v4,cues*(~on)).sigmoid()

        # The charge selected by speech modulates the same visual-to-key
        # contacts used for copying. It cannot produce a key in the host.
        # On a page the focus current is available to keys only while
        # addressing a live answer. It is never an external focus bit.
        power=torch.where(page,emit,torch.ones_like(emit)).float()
        shape=torch.where(page,self.articulate(reply),t[:,64:192])
        optical=torch.cat((t[:,:64]*power,shape,t[:,192:]),1)
        act=self.key_logits(new.v4,optical)
        out=io.Output(motor[:,:5].sigmoid(),aim,out_hand,
                 act[:,:io.K+1].softmax(-1),act[:,io.K+1:].sigmoid(),logits[:,0])
        after=PaperState(new,eye_next,st.recent,st.slow,torch.cat((obs.buttons,obs.keys),1),
                    retained,scan,(speaking&~stop).float(),((st.spent.bool()|stop)&page).float())
        audit=torch.cat((page,here,read,encoded.argmax(1,keepdim=True),begin,
                  emit,reply.argmax(1,keepdim=True),feedback,back.argmax(1,keepdim=True),stop,
                  f,energy.amax(1,keepdim=True)),1)
        # Log the charge for the next letter after an actual key edge.
        reported=self.voice.outlet(talk.voice)
        out=out._replace(text=torch.where(local,reported,out.text))
        obs_now=torch.cat((packet.optical[:,:32],audit,*talk),1)
        return out,after,Packet(packet.local,obs_now,packet.body)
