"""Cold paired PROP requests. No edits, sampling retries or reference forcing."""
import argparse
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import book_reply
from book_stream import digest
from fireside_run import check_record,restore,serialize
from prop_cases import cases,stamp,SALT,FOLLOW,LIMIT,TEMP
import release


@torch.inference_mode()
def measure(run):
    if not re.fullmatch("(?:glint|fleck|spine)wide[123]",run):
        raise ValueError("unregistered PROP model")
    src,=release.HOME.glob("v2workspace*/"+run+".f32")
    dest=src.with_name("prop_"+run+".json")
    if dest.exists():
        raise FileExistsError("no repeat sampling")
    start=time.monotonic()
    net=book_reply.load(release.HOME,src)
    net.decode=lambda ids:ids
    data=dict(run=run,packet=stamp(),weights=digest(src),updates=0,actuated=False,sides=[])
    for side in (0,1):
        prompts=[net.prompt([("user",r["request"])]) for r in cases(side)]
        # Reuse the sampling seed and keep the full batch size on each draw.
        replies,state=net.generate(prompts,limit=LIMIT,temp=TEMP,salt=SALT)
        checkpoint=serialize(state)
        clone=restore(checkpoint,net.net.initial(len(prompts)))
        heard=[[1,*net.tokens(FOLLOW),3,2] for _ in prompts]
        follow,tail=net.generate(heard,state,limit=48)
        again,copy=net.generate(heard,clone,limit=48)
        gap=max(check_record(state,clone),check_record(tail,copy))
        data["sides"].append(dict(replies=replies,follow=follow,delta=gap,same=follow==again))
        print(run,side,max(v["n"] for v in replies),round(time.monotonic()-start,3),flush=True)
    data["seconds"]=time.monotonic()-start
    tmp=dest.with_suffix(".partial")
    with tmp.open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
    if dest.exists():
        raise FileExistsError("duplicate")
    tmp.rename(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run")
    torch.set_num_threads(1)
    measure(parser.parse_args().run)
