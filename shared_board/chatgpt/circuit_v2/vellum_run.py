"""Collect one frozen run of matched answer trials, saving all emitted contacts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import book_reply
from book_stream import digest
from fireside_run import serialize,restore,check_record
from vellum_cases import TASKS,LIMITS,SALT,tests,stamp
import release


def respond(listener,questions,state,limit,temp=0.):
    rows=[([0] if state is None else [])+[1,*listener.tokens(s),3,2] for s in questions]
    listener.decode=lambda ids:ids
    return listener.generate(rows,state,limit=limit,temp=temp,salt=SALT)


@torch.inference_mode()
def evaluate(run):
    assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",run)
    torch.set_num_threads(1)
    start=time.monotonic()
    file,=release.HOME.glob("v2workspace*/"+run+".f32")
    target=file.with_name("vellum_"+run+".json")
    if target.exists():
        raise FileExistsError(run)
    def load():
        return book_reply.load(release.HOME,file)
    live=load()
    batch=list(zip(*tests(),strict=True))
    output={}
    for tag,limit,questions in zip(TASKS,LIMITS,batch[:4],strict=True):
        out,state=respond(live,questions,None,limit,.8 if tag in ("long","short") else 0.)
        output[tag]=out
        if tag=="long":
            original=serialize(state)
            saved=load()
            copy=restore(original,saved.net.initial(len(questions)))
            output["follow"],after=respond(live,batch[-1],state,48)
            replay,again=respond(saved,batch[-1],copy,48)
            gap=check_record(copy,state)
            diff=check_record(after,again)
            equal=sum(x==y for x,y in zip(output["follow"],replay,strict=True))
            proof=dict(identical=equal,state=gap,after=diff,mark=sha256(original).hexdigest(),bytes=len(original))
            del saved
        print(tag,round(time.monotonic()-start,1),max(v["n"] for v in out),flush=True)
    doc=dict(run=run,weights=digest(file),packet=stamp(),proof=proof,results=output,
             seconds=time.monotonic()-start,updates=0,device=False)
    p=target.with_suffix(".partial")
    with p.open("x",encoding="utf8") as stream:
        json.dump(doc,stream,separators=(",",":"),allow_nan=False)
    if target.exists():
        raise FileExistsError(run)
    p.rename(target)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run")
    evaluate(parser.parse_args().run)
