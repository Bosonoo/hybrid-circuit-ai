"""R3ZOOMR. Use paired practice exposures to calibrate the new contact."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from image_cell import (Mirror,CODE,OUT,TAGS,install,checksum,store,load,TAIL,spectrum,
                        dims,embed,unit,features,fingerprint)
from guide_world import practice
from guide_fit import OBSERVATIONS
from step_cell import HOME


@torch.inference_mode()
def fit(tag):
    t=int(time.time())
    net=install(Mirror(tag),tag,"pairs")
    parent=checksum(net)
    a,b=practice(int(tag[-1]),OBSERVATIONS)
    check=fingerprint((a,b))
    assert check==load(OUT/"R3GUIDER"/(tag+"_fit.json"))["practice"]
    scores=[]
    for first,second in zip(a.split(256),b.split(256),strict=True):
        code=features(net,embed(net,first),"pairs")
        predicted=(code @ net.retina).reshape(-1,15,15).clamp_min(0.)
        x=spectrum(predicted,True)
        y=spectrum(dims(second),True)
        scores.append((unit(x.flatten(2))*unit(y.flatten(2))).sum(2))
    all_scores=torch.cat(scores)
    floors=all_scores.quantile(TAIL,0)
    net.register_buffer("floors",floors)
    (HOME/CODE).mkdir(exist_ok=True,parents=True)
    torch.save(floors,HOME/CODE/(tag+".pt"))
    store(OUT/CODE/(tag+"_fit.json"),dict(started=t,ended=int(time.time()),tag=tag,
         parent=parent,model=checksum(net),quantile=TAIL,practice=check,
         n=OBSERVATIONS,median=all_scores.median(0).values.tolist(),floors=floors.tolist()))
    print(tag,int(time.time())-t,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for tag in p.parse_args().jobs:
        fit(tag)
