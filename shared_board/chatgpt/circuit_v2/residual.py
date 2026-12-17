"""V2DELTA. Reassess a confirmed association against its own prediction."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from colour import Dye,voltage,store
from word_contact import unpack
from word_power import revise


def evidence(obs,st):
    strip=obs.pixels[:,:,:8,:8]
    green=strip[:,1]
    marker=(green[:,1::2]-green[:,::2]).mean((1,2))>.84
    tone=((strip[:,0]-strip[:,2]).mean((1,2))*2.).clamp(-1.,1.)
    x,_,_,ready,_=unpack(st.retina)
    strength=(marker&obs.fresh).float()*tone*ready.flatten()
    return strength[:,None],x


def advance(weight,charge,x):
    estimate=(weight*x).sum(1,keepdim=True)/x.square().sum(1,keepdim=True).clamp_min(1.e-6)
    return (weight+charge.abs()*(charge.sign()-estimate)*x).clamp(-3.,3.)


class Residual(Dye):
    def change(self,st,charge,x):
        return advance(voltage(st),charge,x)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        # Dye reads only the previous slow voltages in this transition.
        # Replace its simultaneous store with the residual from that same state.
        out,after,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return out,after,p
        charge,x=evidence(obs,st)
        value=self.change(st,charge,x)
        return out,store(after,value),p


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    a=cli.parse_args()
    revise(a.checkpoint,a.name,cls=Residual,parent=Dye,stage="rehearse_delta",
           description="Subtract the current estimate before a confirmed swatch changes the slow voltages")
