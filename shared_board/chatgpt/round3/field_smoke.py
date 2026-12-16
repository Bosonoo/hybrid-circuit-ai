"""Small exact and intentionally interrupted traces for checking the scorer."""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from field_world import Deck,make,SALTS,PANELS,SIDE,LIMIT
from field_report import replay,measure


def check():
    torch.set_num_threads(1)
    start=torch.tensor([[4,3],[4,3]])
    mask=torch.zeros(2,4,SIDE,SIDE)
    mask[:,0,3,4:8]=1
    mask[:,1,6:10,7]=1
    d=Deck(mask.amax(1),start,mask,torch.tensor([2,2]),torch.zeros(2,4,dtype=torch.bool))
    attempts=["8000922282229".ljust(LIMIT,"x"),"80".ljust(LIMIT,"4")]
    scores=measure(replay(attempts,d),d)
    for key in ("finished","exact","components","clean"):
        assert scores[key].tolist()==[True,False]
    for salt in SALTS:
        for name in PANELS:
            scene=make(salt,name)
            idle=["x"*LIMIT]*len(scene.pen)
            z=measure(replay(idle,scene),scene)
            assert not z["success"].any() and z["untouched"].all()
    print("stroke and deck checks passed")


if __name__=="__main__":
    check()
