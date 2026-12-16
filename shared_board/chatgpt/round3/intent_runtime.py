"""R3LINKR. Only the coupling changes. The speaker and pen are untouched."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from link_state import Linked,weights,router,ear,spelling_head,motor,Radial,HAND
from link_runtime import Board
from intent_lesson import restore as coupling


def factory(tag,dev,source=None):
    base=weights(int(tag[-1])) if source is None else source
    name=tag[0]+"PE"+tag[1]
    return Linked(base,dev,router(tag,dev),ear(tag,dev),spelling_head(tag,dev),
                  coupling(tag,dev),motor(name,dev,Radial,HAND))

class Revised(Board):
    def __init__(self,tag="C1",batch=1,dev="cpu",source=None):
        super().__init__(tag,batch,dev,source,build=factory)
