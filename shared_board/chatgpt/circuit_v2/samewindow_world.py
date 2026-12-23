"""Persistent, offline three-tab desk. Rendering and state transitions only."""
from bookplate_world import Reading
from copy import deepcopy
import numpy as np


class Room(Reading):
    def __init__(self,bank,case):
        super().__init__(bank,case,"")
        self.note=""
        self.chat=[]
        self.announced=False

    def render(self):
        a=super().render()
        if self.announced and not (self.done or self.withdrawn):
            for x in (61,708):
                a[90:94,x:x+2]=[43,125,179]
        return a

    def announce(self,line):
        assert 0<len(line)<=72 and not self.down and not self.pending
        assert not self.announced
        self.message=line
        self.announced=self.changed=True

    def rest(self):
        assert not self.down and not self.pending and self.announced
        assert self.done or (self.opened<0 and not self.choices)
        self.opened=self.selected=-1
        self.viewing=self.focus=self.shift=self.done=self.announced=False
        self.row=0
        self.message=self.text=self.fragment=self.send=""
        self.choices=[]
        self.changed=True

    def click(self,key):
        was=self.opened
        super().click(key)
        if was<0 and self.opened==0:
            # Append at the actual end of the saved draft. No automatic edits.
            self.text=self.note
            self.fragment=""
            self.row=0
            for ch in self.note:
                if ch=="\n":
                    self.row+=1
                    self.fragment=""
                else:
                    if len(self.fragment)==64:
                        self.row+=1
                        self.fragment=""
                    self.fragment+=ch
        if self.done and was==1:
            self.chat.append(self.send)

    def apply(self,signal,disarm):
        armed=int(disarm and self.down and self.clicked is not None)
        if armed:self.clicked=None
        self.step(signal)
        if self.opened==0:
            self.note=self.content=self.text
        return armed

    def recall(self):
        # Complete synthetic state, excluding derived frame cache and immutable atlas.
        return {k:deepcopy(v) for k,v in vars(self).items()if k not in ("base","changed","ink")}

    @classmethod
    def restore(cls,bank,record):
        world=cls(bank,record["case"])
        assert set(record)==set(world.recall())
        vars(world).update(deepcopy(record))
        world.base=None
        world.changed=True
        return world

    def hidden(self):
        other=deepcopy(self)
        other.wish="Hidden expectation."
        other.case.update(label="never shown",phrase="privileged")
        if not self.viewing:
            other.content="Unrequested text."
        other.changed=True
        assert np.array_equal(self.frame(),other.frame())
        return other
