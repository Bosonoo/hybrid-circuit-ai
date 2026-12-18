"""The same pressure law should measure the target currently driving the hand."""
import torch
from compare_hand import Compare
from fourth_line import Open
from dial import Dial


def reference(nominal,stitch,resumed):
    back=(stitch[:,:1]>.5)&(resumed>.5)
    return torch.where(back,stitch[:,1:3],nominal)


class Aligned:
    def arrival_error(self,live):
        return reference(super().arrival_error(live),live.stitch,live.pause.resumed)


class Dock(Aligned,Dial):
    """Same physical intervention on the keyboard-controlled workspace."""


class Seam(Aligned,Compare):
    """Descriptive voice, with the interrupted movement reference."""


class Hinge(Aligned,Open):
    """Legacy voice, identical intervention."""
