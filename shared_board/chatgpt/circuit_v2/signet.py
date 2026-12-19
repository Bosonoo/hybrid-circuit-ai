"""One ROUNDTRIP transition with the trained read, write and speaker contacts."""
import torch
import accord
import defer_cell as d
from isolate_read import MutedRail
from preface import Spent,WIDTH
from round_trip import RoundTrip
from sift_recent import RecentDecision
import thread_memory as t


class Signet(RoundTrip):
    core_type=Spent

    def __init__(self,seed):
        super().__init__(seed)
        assert type(self.core) is MutedRail
        bank=self.core.mix
        self.core=self.core_type(seed,"late")
        self.core.mix=bank
        self.core.onset=accord.Support("all")
        self.core.preference=RecentDecision()


def ablate(state):
    """Exam only. Remove the committed and tentative words in a separate copy."""
    before=state.live.charges
    key=before.lkey.clone()
    assert key.shape[1]==WIDTH+t.ROWS
    for start in (t.PREVIOUS,d.BASE):
        key[:,start:start+t.CONTACTS]=0.
    return state._replace(live=state.live._replace(charges=before._replace(lkey=key)))
