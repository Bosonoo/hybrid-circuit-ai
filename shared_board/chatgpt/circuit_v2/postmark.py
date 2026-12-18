"""One integrated transition. The earlier DOCK weights have to match exactly."""
import torch
from isolate_read import MutedRail
from round_trip import RoundTrip
import trail_memory as line
import thread_memory as t


class Postmark(RoundTrip):
    def __init__(self,seed):
        super().__init__(seed)
        assert type(self.core) is MutedRail
        bank=self.core.mix
        self.core=line.TrailCore(seed)
        self.core.mix=bank
        self.core.per_line=True


def symbols(s):
    key=s.live.charges.lkey
    if key.shape[1]==t.PREVIOUS:
        return None
    return t.partition(key[:,:line.CUT])[1]


def forget(s):
    """Control only. Leave every other state value byte-identical."""
    prior=s.live.charges
    if prior.lkey.shape[1]==t.PREVIOUS:
        return s
    left,bank,right=prior.lkey.split(
        (t.PREVIOUS,t.CONTACTS,prior.lkey.shape[1]-t.PREVIOUS-t.CONTACTS),1)
    mask=torch.cat((left,torch.zeros_like(bank),right),1)
    return s._replace(live=s.live._replace(charges=prior._replace(lkey=mask)))
