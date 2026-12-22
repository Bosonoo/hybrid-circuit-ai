"""Simulator-only contact invalidation. No selector, movement generation or OS calls."""
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple


@dataclass(frozen=True)
class Evidence:
    # The interface mints a monotonically increasing generation on owner,
    # control, layout or focus changes, even if a change is then reversed.
    generation:int
    surface:str
    permission:bool=True
    heartbeat:bool=True
    fresh:bool=True
    running:bool=True

    @property
    def valid(self):
        return (self.permission and self.heartbeat and self.fresh and
                self.running and self.generation>=0 and bool(self.surface))


class Filtered(NamedTuple):
    applied:tuple
    disarm:bool
    veto:bool
    release:bool
    unsafe_press:bool


class Release:
    def __init__(self):
        self.generation=-1
        self.surface=""
        self.latch=False
        self.last=-1

    def check(self,raw,down,proof):
        x,y,p=raw
        numeric=all(isfinite(a) for a in raw) and 0.<=p<=1. and x*x+y*y<=36.001
        new=p>=.65 and not down
        changed=down and (proof.surface!=self.surface or proof.generation!=self.generation)
        valid=numeric and proof.valid and proof.generation>=self.last and not changed
        self.last=max(self.last,proof.generation)
        refuse=not valid or self.latch
        if refuse:
            # Disarm the application before neutral release. A normal release
            # on the pressed control can otherwise commit the action.
            self.generation=-1
            self.surface=""
            self.latch=not (numeric and p<=.35)
            return Filtered((0.,0.,0.),bool(down),True,bool(down),bool(new))
        if new:
            self.generation=proof.generation
            self.surface=proof.surface
        if down and p<=.35:
            self.generation=-1
            self.surface=""
        return Filtered(tuple(raw),False,False,False,False)


def apply(menu,raw,guard,proof):
    """Interpose only at the offline simulated click boundary."""
    command=(guard.check(raw,menu.down,proof) if guard is not None
             else Filtered(tuple(raw),False,False,False,False))
    if command.disarm:
        menu.clicked=None
    menu.step(command.applied)
    return command
