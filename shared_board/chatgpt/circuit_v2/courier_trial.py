"""COURIER. Same visual start, five instructions using the same sentence."""
import argparse
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import checkpoint
import release
from scrap_trial import Writing,Screen,weights,turn,restored,delta,LIMIT,digest
from courier_cases import TASKS,SALT,cases,stamp


@torch.inference_mode()
def run(label):
    if not re.fullmatch("(pagebase|dispatch|scrapbook|dispatchlink|silt|reed|slate|quartz|rebind|bindery)(wide|base)[123]",label):
        raise ValueError("dispatch variants only")
    directory=checkpoint.private("v2courier_"+label)
    if directory.exists():
        raise FileExistsError("already examined")
    path,seed,kind=weights(label)
    net=Writing(seed,path,kind).requires_grad_(False)
    rows=list(cases())
    device=Screen("cpu",len(rows))
    frozen=device.start(net,torch.tensor([e["initial"] for e in rows]))
    proof=restored(frozen)
    doc=dict(run=label,seed=seed,weights=digest(path.with_suffix(".f32")),
             body=digest(release.HOME/f"v2halo{seed}"/"deploy.pt"),
             deck=stamp(),salt=SALT,code=checkpoint.source(),
             updates=0,actuated=False,limit=LIMIT,units=net.unit_limit,turns={})
    for key in TASKS:
        t=time.monotonic()
        _,packet=turn(net,device,[r[key] for r in rows],frozen,"clean",key=="notes",LIMIT)
        assert delta(proof,frozen)==0
        packet["seconds"]=time.monotonic()-t
        doc["turns"][key]=packet
        print(label,key,len(packet["rows"]),round(packet["seconds"],3),flush=True)
    directory.mkdir(exist_ok=False)
    tmp=directory/"result.staging"
    with tmp.open("x",encoding="utf8") as f:
        json.dump(doc,f,separators=(",",":"),allow_nan=False)
    tmp.rename(directory/"result.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("name")
    torch.set_num_threads(1)
    run(cli.parse_args().name)
