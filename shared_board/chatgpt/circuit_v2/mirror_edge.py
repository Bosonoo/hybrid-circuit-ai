"""V2MIRROR. A narrow fork of recital.Recital at the feedback contact.

Preserve the source fingerprint of the original trained module. All other
voltage equations in this method remain identical. test_mirror compares
the two method bodies after removing the three extra lines.
"""
import torch
from torch.nn import functional as F
from core import VOCAB
import contract as io
import clocked
from page import Packet,header,current,CELLS,PaperState
from recital import Recital


class SeenEdge(Recital):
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
        active,sensed=st.mirror[:,:1]>.5,st.mirror[:,1:VOCAB+1]
        back=torch.where(active,sensed,back)
        feedback=torch.where(active,here&(sensed.amax(1,keepdim=True)>.5),feedback)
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
