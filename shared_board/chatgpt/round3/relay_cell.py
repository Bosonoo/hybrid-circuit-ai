"""R3DCR. A common saturated drive, after the same trained optical response."""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from steady_cell import Steady

CODE="R3DCR"
SOURCE=.125
WIRE=.94
VARIANTS=("original","wire","supply")


class Relay(Steady):
    def __init__(self,family,rule):
        super().__init__(family,rule)
        self.variant="both"

    def opto(self,rgb):
        source,link,rate=super().opto(rgb)
        if self.variant in ("both","supply"):
            source=SOURCE*(source>self.threshold.exp()).float()
        if self.variant in ("both","wire"):
            link=WIRE*(link>WIRE/2.).float()
        return source,link,rate
