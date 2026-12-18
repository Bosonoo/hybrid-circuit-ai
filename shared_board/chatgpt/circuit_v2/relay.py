"""One extra path from existing key-effect memory to the old card aperture."""
import torch
from torch.nn import functional as F
from page import header
from scribe import banner,found
from scriber import brightness,support
from seam import Dock


def couple(ink,recalled,authorised,unique,familiar):
    return torch.where(authorised&unique&~familiar,recalled,ink)


class Relay(Dock):
    def currents(self,obs,p,st):
        t=super().currents(obs,p,st)
        raw=p.local[:,3:5,0].flatten(1)
        remembered=torch.cat((st.recent.reshape(len(raw),64,8),st.extra_ink),1)
        code=self.compress(brightness(raw))
        drive,unique,established=support(code,self.known_ink,remembered)
        recalled=self.articulate(F.pad(drive[:,:64],(1,0)))+drive[:,64:] @ self.print_extra
        page=header(obs.pixels)[:,None]
        copying=found(banner(obs.pixels[:,0]),self.source_mark)
        card=(self.alignment(t)>.99)&~page&~copying&obs.fresh[:,None]
        glyph=couple(t[:,64:192],recalled,card,unique,established)
        return torch.cat((t[:,:64],glyph,t[:,192:]),1)
