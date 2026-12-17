"""V2PRINTR. Same wired visual receptor with broader simulator practice."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

import print_fit
from page_fit import marks
import release


class Varied(print_fit.Adapted):
    pass


@torch.no_grad()
def fit(net,original):
    f=release.HOME/"practice_type.npy"
    data=np.load(f,allow_pickle=False)
    stamp=json.loads(f.with_suffix(".json").read_text())
    assert hashlib.sha256(data.tobytes()).hexdigest()==stamp["digest"]
    assert all(not a["name"].lower().startswith(("cour","lucon","consola")) for a in stamp["faces"])
    extra=marks(SimpleNamespace(atlas=torch.as_tensor(data).float()/255.))
    gen=torch.Generator().manual_seed(7930037)
    pieces=[print_fit.distort(original)]
    for j in range(32):
        selected=extra[torch.randperm(len(extra),generator=gen)[:2]]
        # 16 styles per pair. Eight transformed, eight as drawn.
        more=print_fit.distort(selected,7930037+10*j,count=4)
        pieces.append(more[:16])
    x=print_fit.optical(torch.cat(pieces)).flatten(0,1).double()
    a=torch.cat((x,torch.ones_like(x[:,:1])),1)
    target=torch.eye(66,dtype=a.dtype).repeat(len(a)//66,1)
    w=torch.linalg.solve(a.T @ a+.01*torch.eye(a.shape[1]),a.T @ target)
    net.reader.weight.copy_(w[:-1].T)
    net.reader.bias.copy_(w[-1])
    return dict(glyphs=len(a),styles=[0,1],additional=512,additional_source=stamp["digest"],
                ridge=.01,learned=w.numel())


if __name__=="__main__":
    a=print_fit.cli()
    if a.verb=="fit":
        print_fit.calibrate(a,Varied,"rehearse_varied",fit)
    else:
        print_fit.evaluate(a)
