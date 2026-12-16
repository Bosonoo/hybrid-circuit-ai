"""R3SCOPE. Look for movement and for damage after a single utterance."""
import argparse
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from scope_cases import Setting,PAIRS,N,SALTS,ACTIONS
from canvas_exam import Studio,TAGS,OUT,capture,rewind,say,save,INK
from spelling_train import signature

CODE="R3SCOPE"


def receive(s,lines,frame):
    return say(s,lines,None if frame is None else frame.to(s.dev))


def probes(s,w):
    dog=receive(s,["What is my dog's name?"]*N,None)
    shown=receive(s,["What is this?"]*N,w.flashes)
    return dict(dog=dog,shown=shown)


def compare(s,before):
    delta=lambda t:(t!=0).flatten(1).any(-1).tolist()
    changed=s.state[13]-before[13]
    # Context 7 is a temporary speaking row, never a personal address.
    return dict(personal=delta(changed[:,:7]),visual=delta(s.state[INK]-before[INK]),
                eligibility=delta(s.state[19]-before[19]))


@torch.inference_mode()
def scene(s,w):
    s.clear()
    first=[receive(s,q,p) for q,p in w.setup()]
    copy=capture(s)
    normal=probes(s,w)
    results={}
    for key in ACTIONS:
        for allow in (False,True):
            rewind(s,copy)
            line=w.challenge(key,allow)
            result=receive(s,line,w.camera(key))
            change=compare(s,copy)
            after=probes(s,w)
            results[key+str(int(allow))]=dict(query=signature(line),transcript=result,
                                            after=after,**change)
    return dict(stamp=w.proof,initial=first,normal=normal,trials=results)


def run(tag,dev,maker=Studio,code=CODE,source=Setting,salts=SALTS):
    start=int(time.time())
    s=maker(tag,N,dev)
    records={}
    for salt in salts:
        records[str(salt)]=scene(s,source(salt))
        print(tag,salt,int(time.time())-start,flush=True)
    save(OUT/code/(tag+"_test.json"),dict(tag=tag,models=s.parts,panels=records,
                                         begun=start,ended=int(time.time())))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,required=True)
    args=cli.parse_args()
    torch.set_num_threads(1)
    for name in args.jobs:
        run(name,args.device)
