"""Share one view and lower-strip measurement within one inference tick.

Policy weights, live state and the ordinary methods remain unchanged. No
patch survives the tick. No exposure is skipped. See ONEVIEW.md.
"""
from compare_hand import Compare
from dial import contacts,spatial,switch,voltage
from folio import Folio
from mail_hand import BOTTOM
from pane_field import HEIGHT,WIDTH,NATIVE
from pending import evidence
from round_trip import RoundTrip
from scale_back import Travel
from visor import isolate
from word_contact import unpack


class OneView(RoundTrip):
    def tick(self,obs,st,text=None,valid=None,cut=False):
        if cut or self.bypass or self.mute_mail:
            return super().tick(obs,st,text,valid,cut)
        shape=obs.pixels.shape[-2:]
        wide=shape==(HEIGHT,WIDTH)
        if wide:
            # The original checks the launch and return on a second and a
            # third call to patch, masked by this exact same verification.
            # A rejected window has no switch permissions in either route.
            raw,lens=Travel.observe_field(self,obs,st)
            allowed=lens[:,5:6]>.5
            state=st._replace(lens=lens)
        elif shape==(NATIVE,NATIVE):
            raw=obs
            allowed=obs.fresh[:,None]
            state=st
        else:
            raise ValueError("Unsupported optical dimensions")
        icon,rim=contacts(raw.pixels[:,:,BOTTOM:],self.inbox)
        _,seen,_,_=evidence(raw,st)
        frame=isolate(raw,seen&allowed,rim)
        y,live,p=Compare.tick(self,frame,state,text,valid,cut)
        # At native size VISOR passes its masked row 109 to DIAL. At large
        # size DIAL originally re-sampled that row from the unmasked field.
        upper=raw.pixels if wide else frame.pixels
        forward=voltage(self.launch_sense(upper),self.dial)
        _,_,_,ready,visible=unpack(live.retina)
        launch=(ready>.5)&(visible>.5)&(live.arm.permit>.5)&obs.fresh[:,None]&(live.pause.pending<.5)
        keys=switch(y.keys,forward,launch&allowed,obs.keys)
        back=voltage(spatial(icon,rim),self.dial)
        receipt=seen&(st.pause.report>.5)&(st.pause.used[:,:1]>.5)&(
                    st.pause.pending<.5)&~obs.buttons.bool().any(1,keepdim=True)
        keys=switch(keys,back,receipt&allowed,obs.keys)
        return y._replace(keys=keys),live,p


class OneFolio(Folio,OneView):
    """Keep BLINK's exposure and post-move test and GLANCE's upper search."""


VARIANTS={RoundTrip:OneView,Folio:OneFolio}
