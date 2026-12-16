"""Inputs only. Locate cross-runtime differences without inspecting predictions."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from region_test import Deck,BASE,examination,settings,save,OUT,fingerprint
from gesture_world import segments


def probes():
    settings()
    book=Deck("cpu",True,BASE)
    q=examination(book,134111,8,0)
    g=torch.Generator().manual_seed(134111)
    tensors={"segments":segments("cpu"),"uniform":torch.rand(128,24,3,15,15,1,generator=g),
             "card_id":q.point,"answer":q.name,"drawing":q.drawing,"stale":q.stale}
    for title,stim in zip(["history","target","direct","cycle"],q[:4],strict=True):
        for key,item in zip(["tail","tokens","pixels"],stim,strict=True):
            tensors[title+"_"+key]=item
    results={}
    for k,t in tensors.items():
        info=dict(sig=fingerprint([t]),shape=list(t.shape))
        if t.is_floating_point():
            info.update(rounded=[fingerprint([(t.double()*n).round().int()]) for n in (256,1024,16384)],
                        low=float(t.min()),high=float(t.max()),mean=float(t.double().mean()))
        results[k]=info
    return dict(proof=q.proof,fields=results)


if __name__=="__main__":
    arg=sys.argv[1]
    assert arg in ("host","reference")
    save(OUT/"R3TRD"/(arg+"_inputs.json"),probes())
