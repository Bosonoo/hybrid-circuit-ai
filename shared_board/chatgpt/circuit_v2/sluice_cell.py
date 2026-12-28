"""SLUICE. Two bounded changes to existing currents. No new parameters or long-term state."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sparekey_cell import step as prior,deposit,torch

MODES=("normal","guard","invert","local","joint")


def emphasize(d):
    return 64.*d/(1.+63.*d)


def step(floor,layer,reader,bank,seen,subject,mode):
    assert mode in MODES
    output,log=prior(floor,layer,reader,bank,seen,subject,"conflict")
    saved,edges,path,echo,direct,posted=log
    stored,(answer,semantic),details,kept,prime,marks,gain,aux=output
    read,hold,signal=aux[5:]
    if mode in ("guard","invert","joint"):
        protect=1.-hold if mode=="invert"else hold
        stored=deposit(saved,seen,posted*protect[:,:,None])
    if mode in ("local","joint"):
        # Keep the total contribution from the two assignment paths fixed.
        answer=answer+(read*(emphasize(direct)-direct))[:,:,None]*(signal-echo)
    return (stored,(answer,semantic),details,kept,prime,marks,gain,aux),log
