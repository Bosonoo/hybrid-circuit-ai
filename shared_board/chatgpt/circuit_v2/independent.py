"""Distinguish a secondary search current from a primary paint request."""
import torch
from content import END
from pending import Pending


class Independent(Pending):
    def attend(self,obs,st):
        light,pre=super().attend(obs,st)
        # A palette search can still excite the ordinary motor contacts.
        # Do not discharge an already earned primary receipt on a right
        # search. Proof continues to compare the actual two visible wells.
        flat=pre.slow.flatten(1)
        offset=END+6
        evidence=flat[:,offset:offset+1]*(1.-st.pause.seek)
        updated=torch.cat((flat[:,:offset],evidence,flat[:,offset+1:]),1)
        return light,pre._replace(slow=updated.reshape_as(pre.slow))
