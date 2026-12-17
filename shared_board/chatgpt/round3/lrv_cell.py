"""R3LEXR. Keep the impulse even when it has no destination.

The original first physical effect now sends charge to the terminal
with the least learned coupling. The decision readout is unchanged.
"""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from lex_cell import (Lex as Prior,TAGS,HOME,OUT,CLAMPS,COILS,store,load,choose,
                      run_three,correct,checksum,prefix,show,think,restored,
                      fingerprint,numeric)

CODE="R3LEXR"
SALTS=(372817,690271)
ARMS=("prior","cut","single","all")


def floating(links,conductance):
    # Occupancy and outgoing activity come entirely from this state.
    # No extra terminal is reserved. When all are busy even the least
    # coupled terminal can have a destination.
    load=links[...,-1].abs()+conductance.abs().sum(-1)
    v=F.one_hot(load.argmin(-1),load.size(-1)).to(links.dtype)
    return v


class Lex(Prior):
    def __init__(self,tag,arm="all",fitting=False):
        assert arm in ARMS
        super().__init__(tag,"all",fitting=arm!="prior")
        self.mode=arm
        if not fitting and arm!="prior":
            proof=load(OUT/CODE/(tag+"_fit.json"))
            assert proof["parent"]==checksum(self)
            source="single" if arm=="single" else "all"
            fit=torch.load(HOME/CODE/(tag+".pt"),weights_only=True,map_location="cpu")
            self.coils.copy_(fit[source])
            assert proof["models"][source]==checksum(self)

    def observe(self,packet,state=None,film=None,force=None):
        z=super().observe(packet,state,film,force)
        if film is None or self.mode in ("prior","cut"):
            return z
        st,x,c,enabled,contact,mass=z
        v=floating(st.sensory.links,st.conductance)
        q=choose(enabled & c.eq(0),v,st.charge)
        st=st._replace(charge=q)
        return st,x,c,enabled,contact,mass
