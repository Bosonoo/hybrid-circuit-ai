"""Act from the existing visible stop current. No labels or simulator access."""
import numpy as np
import broadsheet_cell as older
from broadsheet_cell import Continuous,initial,marker
from keyway_cell import Writer,locate
from pinionr_cell import steer,withdraw


class Fingers(Writer):
    def __init__(self,previous,pair,weights):
        self.p=previous.p
        self.w=previous.w
        self.kind=previous.kind
        self.clock=previous.clock
        self.pair=pair
        self.volts=weights

    def drive(self,st,aim,pos,down):
        if st.phase<2 or not 0<=st.next_key<95:
            return super().drive(st,aim,pos,down)
        a,m=steer(self.p,self.kind,st.memory[None],aim[None],pos[None],
                  np.array([down],np.float32),self.pair,self.volts,"both")
        return a[0],st._replace(memory=m[0],held=down)


def tick(policy,rgb,s,age=0):
    command,after,item=older.tick(policy,rgb,s,age)
    if not age and isinstance(policy.hand,Fingers)and after.declines>s.declines:
        button=locate(rgb)
        pen=s.working.pen
        if button is not None and button[1]and pen.phase>=2 and 0<=pen.next_key<95:
            assert item is not None and not command.any()
            # Same switching threshold as the earlier contact test, from
            # the model's observed permission. No held physical button.
            command=withdraw(policy.hand.pair,np.float32(button[1]),float(item.lag[-3]>.5))
    return command,after,item
