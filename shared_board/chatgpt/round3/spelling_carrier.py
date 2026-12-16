"""R3ZR. Split content from a common signal at the incoming copy contact."""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spelling_current import Verbatim,TERM,COPY,encode,render,spelling,SLOTS,POSITIONS,CHANNELS
from spelling_current import weights,router,load
from spelling_train import restore
from long_visit import PEOPLE

CARRIER=PEOPLE[0]
assert CARRIER=="Rex"


def stimulus(raw,active,position,pattern):
    # Inactive paths must deliver the original signal untouched.
    # An admitted word uses one frozen sound at the learned COPY site.
    # The actual token still drives spelling(ids,term) below.
    if active>0 and position!=TERM and COPY in pattern:
        return render(CARRIER,1,0,pattern)
    return render(raw,active,position,pattern)


class Carrier(Verbatim):
    def listen(self,state,idx,raw):
        ids=encode(raw,self.dev)
        accept,term,pattern,nxt=self.ear.hear(ids,state[12].index_select(0,idx))
        state[12].index_copy_(0,idx,nxt)
        enable=accept>0
        asserted=enable & term.ne(TERM) & pattern.eq(COPY).any(-1)
        meta=torch.cat((enable.long()[:,None],term[:,None],pattern),1).tolist()
        phrases=[stimulus(a,*z[:2],z[2:]) for a,z in zip(raw,meta,strict=True)]
        incoming=encode(phrases,self.dev)
        code=self.message(state,idx,incoming)
        self.release(state,idx,code,asserted)
        # Only the new sensory word can write this array. Asking a question
        # leaves it alone. No examiner-supplied topic, address or timing.
        old=state[13].view(-1,POSITIONS,CHANNELS)
        j=SLOTS*idx+code
        new=spelling(ids,term)
        old.index_copy_(0,j,torch.where(asserted[:,None,None],new,old.index_select(0,j)))
        state[14].index_copy_(0,idx,enable)
        # The input interface supplies Q, colon, space and newline, A,
        # colon, space. The opportunity to answer starts at that final space.
        state[15].index_copy_(0,idx,incoming.ne(0).sum(1)+7)
        state[16].index_fill_(0,idx,1.)
        state[17].index_fill_(0,idx,0.)
        state[18].index_fill_(0,idx,0.)
        return phrases,code


def factory(tag,dev,source=None):
    if source is None:
        source=weights(int(tag[-1]))
    return Carrier(source,dev,router(tag,dev),load(tag,dev),restore(tag,dev))
