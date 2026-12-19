"""Different integration rates within the single circuit.

The learned end contact stays high only after an opening and its closure.
While this signal is high, a suffix reaches the preference decision through
the usual local delay lines. No token or role is compared to text.
"""
import torch
from preface import Spent,WIDTH
from signet import Signet


def pending(key,now,valid):
    return valid & (key[:,WIDTH-1:WIDTH]>.5) & (now[:,:1]<.5)


class ShuntCore(Spent):
    freeze=False

    def physical(self,sense,old,text,valid,key,now):
        lit=pending(key,now,valid)
        revised,y,top=super().physical(sense,old,text,valid&~lit,key,now)
        if self.freeze:
            # Offline upper-bound control only. Holding the visual activity
            # as well could interfere with a stop during a long sentence.
            revised=type(old)(*(torch.where(lit,a,b) for a,b in zip(old,revised,strict=True)))
            top=torch.where(lit[:,:,None],old.v4[:,None],top)
            y=torch.where(lit[:,:,None],old.vo[:,None]*self.cfb.beta.float(),y)
        return revised,y,top


class CompleteHold(ShuntCore):
    freeze=True


class Shunt(Signet):
    core_type=ShuntCore


class PauseAll(Signet):
    core_type=CompleteHold
