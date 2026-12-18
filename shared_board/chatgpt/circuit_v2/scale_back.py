"""Express the previous physical movement in the scale that preceded it."""
import torch

from land import Land
from seam import Dock


def carried(motion,previous):
    valid=previous[:,5:6]>.5
    earlier=(previous[:,2:3]/16.).clamp_min(1.)
    return motion/torch.where(valid,earlier,1.)


class Travel:
    def observe_field(self,obs,st):
        scene,updated=super().observe_field(obs,st)
        return scene._replace(displacement=carried(obs.displacement,st.lens)),updated


class ScaleBack(Travel,Dock):
    """Only the previous scale changes the travel signal."""


class ScaleLand(Travel,Land):
    """Same sensory coupling in the calibrated contact comparator."""
