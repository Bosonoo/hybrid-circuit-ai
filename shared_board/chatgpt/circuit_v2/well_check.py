"""The recorded white palette failure. Counterfactual pixels, never a score."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import mini_windows as ui
from paperlight import isolated
from well import neighbours
from trainer import now


@torch.no_grad()
def run(a):
    root=ck.private("v2studiobase1")
    origin=14050719
    doc=json.loads((root/f"desk_{origin}.json").read_bytes())
    r=doc["rows"][62]
    assert r["actual"]=="white" and r["first"]=="well_find"
    net,_=assembly.load("v2studio1/u000250.pt","cpu")
    _,_,_,mix=ui.colour.deck(origin,40)
    board=ui.screens(origin,mix,"base")
    k=r["layout"]
    image=board.frames[k,ui.WELLS].float()/255.
    centre=board.locations[k,ui.WELLS][board.identity[k,ui.WELLS]==r["goal"]].flatten()
    cursor=torch.tensor(r["cursor"][-1])
    colour=torch.from_numpy(ui.colour.SWATCH[r["goal"]]).float()/255.
    grid=torch.arange(128)
    def near(p,n):
        m=(grid-p.round()[:,None]).abs()<=n
        return m[1,:,None]&m[0,None,:]
    rows=[]
    for op in ("observed","reversed","shifted"):
        frame=image.clone()
        if op=="reversed":
            frame=frame.flip(2)
            loc=torch.stack((127-centre[0],centre[1]))
        elif op=="shifted":
            frame=frame.roll(16,1)
            loc=centre+torch.tensor([0,16])
        else:
            loc=centre
        mask=near(loc,3)
        for point in (False,True):
            light=torch.where(near(cursor,1),.98,frame) if point else frame
            base=net.compare(colour[None],light[None])
            seen=cursor if point else torch.full_like(cursor,-4.)
            response=neighbours(isolated(base),seen[None])[0]
            outside=response.masked_fill(mask,0.)
            row=dict(placement=op,visible=point,goal=loc.tolist(),
             target=float(response[mask].sum()),off=float(outside.sum()),
             outside_count=int((outside>.01).sum()),peak=float(outside.max()),
             positions=torch.nonzero(outside>.01)[:24].tolist())
            rows.append(row)
            print(op,point,row["target"],row["off"],row["positions"][:4])
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    ck.record(dest/"white_check.json",dict(at=now(),privileged=True,os_input=False,usd=0,
                     cursor=cursor.tolist(),source=root.name,index=62,origin=origin,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    run(p.parse_args())
