"""Original PAD retention with the current two-window page circuit, clean light."""
from pathlib import Path
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from pad_trial import prompts,direct,physical,SALT,digest,checkpoint,release
from scrap_trial import Screen,Writing,weights

MODELS=("pagebase","scrapbook","dispatch","dispatchlink","slate","quartz","rebind","bindery")


def record(stem,seed):
    if stem not in MODELS or seed not in (1,2,3):
        raise ValueError("PAD fit")
    path,n,kind=weights(stem+"base"+str(seed))
    assert n==seed
    return path,kind,checkpoint.private(f"v2backpage{stem}basefull{seed}")


@torch.inference_mode()
def measure(stem,seed,blocks=8):
    path,kind,folder=record(stem,seed)
    model=Writing(seed,path,kind).requires_grad_(False)
    outcome=dict(model=stem,seed=seed,width="base",pairs=blocks*4,salt=SALT,os_input=False,updates=0,
                 body=digest(release.HOME/f"v2halo{seed}"/"deploy.pt"),language=digest(path.with_suffix(".f32")),
                 code={name:digest(Path(__file__).with_name(name+".py")) for name in
                       ("pageclock_pad","pad_trial","pad_cases","scrap_trial","margin_sheet","pad_sheet")},
                 blocks=[])
    for j in range(blocks):
        start=time.monotonic()
        prompts_now,views=prompts(blocks*4,j)
        deck=Screen("cpu",len(views))
        fast=direct(model,deck,prompts_now,views,"clean")
        audit=physical(model,deck,prompts_now,views,"clean",j==0)
        outcome["blocks"].append(dict(block=j,mode="clean",fast=fast,seconds=time.monotonic()-start,**audit))
        print(stem,seed,j,len(views),sum(r["end"] for r in audit["rows"]),round(time.monotonic()-start,3),flush=True)
    return folder,outcome


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    opt=cli.parse_args()
    torch.set_num_threads(1)
    if record(opt.model,opt.seed)[-1].exists():
        raise FileExistsError("preserve previous PAD test")
    folder,obj=measure(opt.model,opt.seed)
    folder.mkdir(exist_ok=False)
    with (folder/"result.json").open("x",encoding="utf8") as f:
        json.dump(obj,f,separators=(",",":"),allow_nan=False)
