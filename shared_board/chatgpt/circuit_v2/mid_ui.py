"""Move the interruption into the wall. There is no access to a live device."""
import torch
import pause_ui as app
from runtime import copy


STOPS=(31,59,83,109)


def deadlines(n,device):
    positions=torch.arange(n,device=device)%len(STOPS)
    return torch.tensor(STOPS,device=device)[positions]


class Interrupted(app.Loop):
    """End the prefix on an applied sample, without changing the live response."""
    def __init__(self,net,board,state):
        self.count=torch.zeros_like(state.window)
        self.limit=deadlines(len(state.window),state.window.device)
        super().__init__(net,board,state,prefix=True)

    def step(self):
        new,z=app.tick(self.net,self.b,self.s)
        self.count.add_(z.applied&~self.done)
        current=app.choose(self.done,self.s,new)
        self.done.logical_or_(self.count>=self.limit)
        copy(self.s,current)
        return z

    def run(self,board,state,steps):
        self.count.zero_()
        return super().run(board,state,steps)


def return_to_canvas(previous,now):
    # The simulator's owner pane accepts keyboard edges. It cancels mouse
    # contact at focus loss. The scorer checks even the first raw proposal.
    # Reconcile only the UI's latch. The policy and body continue without
    # replacement and both measured pigment samples stay as they were.
    b=now.body
    side=(b.buttons[:,0]>.5).long()+2*(b.buttons[:,1]>.5).long()
    assert not side.any()
    return previous._replace(body=b,live=now.live,side=side,anchor=side-1)
