"""V2DYE. Signed optical plasticity inside the shared state, on one owner strip.

No imports from the colour generator, teacher or scorekeeper. This prototype
reserves 1,024 of the dormant personal voltages for two opposed associations.
The horizontal mark and the red-minus-blue channel are hand-designed.
"""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

from word_contact import identify,unpack,D
from word_power import Evidence,revise


def voltage(st):
    return st.slow.flatten(1)[:,:D]


def store(st,value):
    spare=st.slow.flatten(1)[:,D:]
    return st._replace(slow=torch.cat((value,spare),1).reshape_as(st.slow))


def preference(st):
    x,_,_,ready,_=unpack(st.retina)
    return ((voltage(st)*x).sum(1)*.2).clamp(-1.,1.)*ready.flatten()


class Dye(Evidence):
    def tick(self,obs,st,text=None,valid=None,cut=False):
        if cut:
            return super().tick(obs,st,text,valid,cut)
        rgb=obs.pixels
        strip=rgb[:,:,:8,:8]
        green=strip[:,1]
        across=(green[:,1::2]-green[:,::2]).mean((1,2))>.84
        along=identify(green.flatten(1)).flatten()
        colour=((strip[:,0]-strip[:,2]).mean((1,2))*2.).clamp(-1.,1.)
        trace,_,_,ready,_=unpack(st.retina)
        update=(across&obs.fresh).float()*colour*ready.flatten()
        # One concurrent activity update. A visible swatch consumes
        # the previously completed line. An ordinary owner page does not.
        changed=(voltage(st)+update[:,None]*trace).clamp(-3.,3.)
        focus=along*preference(st)
        red,green,blue=rgb.unbind(1)
        axis=red-blue
        # A colour disagreement weakens that opponent current. It never
        # supplies a location or an action. A blank trace leaves it alone.
        attenuation=(-axis.sign()*focus[:,None,None]).clamp(0.,1.)
        loss=attenuation+across[:,None,None].float()*(1.-attenuation)
        delta=.5*axis*loss
        light=torch.stack((red-delta,green,blue+delta),1)
        out,after,p=super().tick(obs._replace(pixels=light),st,text,valid,cut)
        return out,store(after,changed),p


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    a=cli.parse_args()
    revise(a.checkpoint,a.name,cls=Dye,parent=Evidence,stage="rehearse_colour",
           description="Use a bounded association to bias the opposed colour response")
