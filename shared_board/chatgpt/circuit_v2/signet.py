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
    # SALUTE holds only the index of a changed row in its six extra
    # currents. Preserve these in a words-only ablation.
    assert key.shape[1] in (WIDTH+t.ROWS,WIDTH+2*t.ROWS)
    for start in (t.PREVIOUS,d.BASE):
        key[:,start:start+t.CONTACTS]=0.
    return state._replace(live=state.live._replace(charges=before._replace(lkey=key)))
