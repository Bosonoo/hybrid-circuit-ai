"""Use the same physical key/light associations on both sides of a conversation.

Mirror is versioned for exact 200-step restarts. Keep that file byte-for-byte
stable. The regression test checks the two differences in this method against
the source (virtual dispatch and the agreement channel).
"""
import torch
import contract as io
from contact_time import ContactTime
from core import VOCAB
from mirror import Mirror,Written,region,optical
from page import header
from pane_field import HEIGHT,WIDTH
from quiet_ink import contrast
from scriber import support,brightness


def check_effect(net,st,cell,following,gain,letter,fresh):
    meter=optical(net,cell,following,gain,letter,fresh)
    recent=st.recent.reshape(len(cell),64,8)
    bank=torch.cat((recent,st.extra_ink),1)
    response,sure,known=support(net.compress(brightness(cell)),net.known_ink,bank)
    # The original 64 associations have language outputs 1..64. A
    # different print-only glyph cannot equal any of those letters.
    matches=(response[:,:64]*letter[:,1:]).sum(1,keepdim=True)>.5
    agree=torch.where(sure&~known,matches.float(),meter[:,2:3])
    return torch.cat((meter[:,:2],agree,meter[:,3:]),1)


class Measured(Mirror):
    def tick(self,obs,st,text=None,valid=None,cut=False):
        if obs.pixels.shape[-2:]==(HEIGHT,WIDTH):
            obs,lens=self.observe_field(obs,st)
            st=st._replace(lens=lens)
        light=obs.pixels[:,0]
        page=header(obs.pixels)[:,None]
        fresh=obs.fresh[:,None]
        armed,position,debt,sent,latched=st.mirror.split((1,1,1,1,VOCAB),1)
        pending=latched.amax(1,keepdim=True)>.5
        edge=(obs.keys[:,:io.K]>st.held[:,3:3+io.K]).any(1,keepdim=True)
        key=self.key_read(obs.keys)
        requested=torch.where(pending,latched,key)
        active=(armed>.5)&(st.speak>.5)&page
        busy=debt>.5
        acknowledged=edge&(key.amax(1,keepdim=True)>.5)
        act=active&~busy&(acknowledged|pending)
        meter=check_effect(self,st,region(light,position),region(light,position+1.),
                       contrast(light)[:,None],requested,fresh)
        response,fingers=self.confirmation(meter)
        choice=response.argmax(1,keepdim=True)
        # Only a clear reading can release the stored event. The
        # inhibited language input and the actual body input are distinct.
        accept=act&fresh&(choice==0)
        disagree=act&fresh&(choice==1)
        wait=act&(~fresh|(choice==3))
        feed=torch.cat((active.float(),requested*accept),1)
        out,new,packet=super(Mirror,self).tick(obs,st._replace(mirror=feed),text,valid,cut)
        here=packet.optical[:,33:34]>.5
        armed_now=((armed>.5)|((st.speak<.5)&here&(meter[:,:1]>.9)))&page
        restore=busy&here&(meter[:,:1]>.9)
        # The learned ordinary-key vector is available only while the
        # body is at rest, after an observed discrepancy. A lost receipt
        # cannot repeat the erase key.
        back=active&busy&~restore&here&(sent<.5)&~obs.keys.bool().any(1,keepdim=True)
        inhibit=active&(busy|pending|(act&~accept))
        idle=torch.zeros_like(out.keys)
        corrective=fingers[1:2].softmax(-1)
        keys=torch.where(inhibit,torch.where(back,corrective,idle),out.keys)
        out=out._replace(keys=keys,modifiers=out.modifiers*(~inhibit))
        clock=accept&here
        mark=torch.cat((armed_now.float(),(position+clock.float()).clamp_max(48.),
               (disagree|(busy&~restore)).float(),(back|((sent>.5)&~restore)).float(),
               requested*wait),1)
        mark=mark*armed_now
        return out,Written(*new,mark),packet


class Reflect(ContactTime,Measured):
    """Replace only the old receipt on the existing transition."""
