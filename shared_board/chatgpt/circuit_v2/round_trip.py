"""Keep the keyboard's full field and the hand's selective input.

VISOR controls key choice on the small marked tray. MAIL reads that
same tray from the unaltered large view. The hand sees attenuated
light only at a verified sheet, through its existing sensory path.
"""
from dial import contacts
from mail_hand import BOTTOM
from pending import evidence
from scale_back import Travel
from visor import Visor,isolate


class RoundTrip(Travel,Visor):
    def observe_field(self,obs,st):
        local,lens=super().observe_field(obs,st)
        _,rim=contacts(local.pixels[:,:,BOTTOM:],self.inbox)
        _,seen,_,_=evidence(local,st)
        return isolate(local,seen&(lens[:,5:6]>.5),rim),lens
