"""Read a fitted listener and verify it against the registered record."""
from pathlib import Path
import json
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stance_fit import CODE,TAGS,Stance,OUT,HOME,checksum


def fitted(tag,dev):
    if tag not in TAGS:
        raise ValueError("Invalid stance tag.")
    checkpoint=torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True)
    net=Stance(tag[0],tag[1]=="I")
    net.load_state_dict(checkpoint)
    receipt=json.loads((OUT/CODE/(tag+"_fit.json")).read_text(encoding="utf8"))
    assert receipt["model"]==checksum(net) and receipt["tag"]==tag
    return net.eval().requires_grad_(False).to(dev)
