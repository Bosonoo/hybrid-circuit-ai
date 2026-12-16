"""R3DC descriptive diagnosis after seeing the failures. No further fits."""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from steady_fit import Steady,HOME,OUT,CODE,TAGS,checksum
from flood_world import COLORS
from flood_report import read,write


@torch.inference_mode()
def inspect():
    torch.set_num_threads(1)
    rows=[]
    rgb=torch.from_numpy(COLORS)
    r=torch.Generator().manual_seed(643)
    photo=(rgb[None,:,:]+(torch.rand(8192,3,3,generator=r)-.5)*.07).clamp(0,1)
    for tag in TAGS:
        net=Steady(*tag[:2])
        net.load_state_dict(torch.load(HOME/CODE/(tag+".pt"),weights_only=True,map_location="cpu"))
        assert checksum(net)==read(OUT/CODE/(tag+"_fit.json"))["model"]
        s,k,a=net.opto(photo)
        tau=net.threshold.exp()
        estimate=(tau/s[:,2].mean()).log()/k[:,0].mean().log()
        for j,kind in enumerate(("floor","barrier","target")):
            row=dict(model=tag[:2],seed=tag[-1],sample=kind,wait=float(tau),
                     ideal_open_hops=float(estimate))
            for key,z in (("source",s),("transmit",k),("rate",a)):
                part=z[:,j]
                row.update({key+"_min":float(part.min()),key+"_mean":float(part.mean()),
                            key+"_max":float(part.max())})
            rows.append(row)
        print(tag,round(float(estimate),2))
    write(OUT/CODE/"diagnosis.csv",rows)


if __name__=="__main__":
    inspect()
