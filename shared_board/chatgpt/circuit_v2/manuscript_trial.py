"""MANUSCRIPT. No text injection or real operating-system events.

All grader and supervisor data remain on this side of Screen.tick. A page
is reconstructed only from events that actually landed. Never feed these
strings to the policy. The app renders the latest 128 visible characters.
"""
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
from book_stream import digest
from bookmark_trial import turn,alter,restored,delta
from manuscript_cases import cases,stamp,REQUESTS,VIEWS,LIMIT,OTHER,UNITS
from scrap_trial import Screen,Writing,weights


class LongWriting(Writing):
    unit_limit=UNITS


def publish(folder,key,entry):
    path=folder/(key+".json")
    candidate=folder/(key+".part")
    if path.exists():
        raise FileExistsError("use a fresh trial")
    with candidate.open("x",encoding="utf8") as f:
        json.dump(entry,f,separators=(",",":"),allow_nan=False)
    candidate.rename(path)


def plate(run):
    if not re.fullmatch("(pagebase|scrapbook|dispatchlink|slate|quartz|rebind|bindery)base[123]",run):
        raise ValueError("trial arm")
    return checkpoint.private("v2manuscript_"+run)


@torch.inference_mode()
def record(run):
    folder=plate(run)
    path,seed,kind=weights(run)
    net=LongWriting(seed,path,kind).requires_grad_(False)
    rows=list(cases())
    views=torch.tensor([v["initial"] for v in rows])
    device=Screen("cpu",len(rows))
    start=device.start(net,views)
    before=restored(start)
    folder.mkdir(exist_ok=False)
    proof=dict(source=run,seed=seed,n=len(rows),prompt=stamp(),updates=0,greedy=True,actuated=False,
               weights=digest(path.with_suffix(".f32")),body=digest(release.HOME/f"v2halo{seed}"/"deploy.pt"),
               units=UNITS,long_ticks=LIMIT,other_ticks=OTHER,
               code={n:digest(Path(__file__).with_name(n+".py")) for n in
                     ("manuscript_trial","scrap_trial","bookmark_trial","pad_launch","pad_sheet","margin_sheet","typeset")})
    publish(folder,"proof",proof)
    def ask(s,key,label,mode="clean",restart=False):
        first=restored(s)
        tick=time.monotonic()
        out,doc=turn(net,device,[row[key] for row in rows],s,mode,restart,LIMIT if key=="long" else OTHER)
        assert delta(first,s)==0
        doc.update(key=key,label=label,seconds=time.monotonic()-tick)
        publish(folder,label,doc)
        print(run,label,len(rows),sum(v["end"] for v in doc["rows"]),doc["rows"][0]["ticks"],
              round(doc["seconds"],2),flush=True)
        return out
    for key in ("ask","wait","sum","short","long"):
        result=ask(start,key,key)
        assert delta(before,start)==0
        if key in ("long","short"):
            later=ask(result,"sum",key+"_interrupt")
            for variant in VIEWS:
                fork=alter(later,variant)
                assert delta(fork.world.sheet,later.world.sheet)==0
                ask(fork,"read",key+"_"+variant,variant,restart=(variant=="twin"))
    publish(folder,"finished",dict(prompt=stamp(),turns=15))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run")
    opt=cli.parse_args()
    torch.set_num_threads(1)
    record(opt.run)
