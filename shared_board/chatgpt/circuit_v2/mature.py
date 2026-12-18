"""One joint electrical state for authority, return and recent speed.

The optical factor is eligible only after comparing the frozen movements.
No subpolicy loading, invocation, or weights from the GRU in this path.
"""
from collections import namedtuple

from local_order import Deliberate
from pending import State
from steady import Stability,Pupil


Live=namedtuple("Live",State._fields+("velocity",))


class Mature(Stability,Deliberate,Pupil):
    state_type=Live


class RecentSpeed(Stability,Deliberate):
    state_type=Live
