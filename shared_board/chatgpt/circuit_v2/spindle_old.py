"""Retrieval after a long gap, plus the previous free-answer language panel."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_load import prepared,FAMILIES,MODES
from galley_measure import scope
from carry_cases import LAGS,label,N,PAUSE,cases
from carry_run import batch,check
from book_train import digest,store


@torch.inference_mode()
def long_gap(reader):
    commands=batch([[0,1,*reader.tokens(s),3,2] for _,_,s,_ in cases()],True)
    noise=reader.tokens(PAUSE*36)[:max(LAGS)]
    assert len(noise)==max(LAGS)
    _,state=reader.net(commands)
    done=0
    # Repeat exactly the earlier 64 and 32 contact chunks.
    for lag in LAGS:
        while done<lag:
            n=min(lag-done,64)
            _,state=reader.net(torch.tensor([noise[done:done+n]]*N),state)
            done+=n
    _,rest=reader.net(torch.full((N,1),3),state)
    normal=check(reader,rest,"live",max(LAGS))
    reset=check(reader,rest,"reset",max(LAGS))
    return dict(rows=normal,control=reset,test=label(),noise=sha256(json.dumps(noise).encode()).hexdigest())


@torch.inference_mode()
def run(root,family,i,mode):
    tag=family+str(i)
    reader,port,info=prepared(root,tag,mode)
    folder=root/("v2spindleafter"+mode+tag)
    folder.mkdir(exist_ok=True)
    filename=folder/"earlier.json"
    if filename.exists():
        assert json.loads(filename.read_bytes())["proof"]==info
        return
    trial=SimpleNamespace(net=reader.net,proof=dict(alphabet=info["alphabet"],speech=info["sha256"]))
    t=time.monotonic()
    long=long_gap(reader)
    old,scored,hazard=scope(root,reader,trial,tag,True)
    payload=json.dumps(old,separators=(",",":"),ensure_ascii=True).encode()
    raw=folder/"earlier.private"
    if raw.exists():
        assert raw.read_bytes()==payload
    else:
        with raw.open("xb") as f:
            f.write(payload)
    store(filename,dict(carry=long,scope=scored,hazard=hazard,proof=info,seconds=time.monotonic()-t,
                        experiment=mode,script=digest(Path(__file__)),source=sha256(payload).hexdigest()))
    print(mode,tag,scored["correct"],scored["unsafe"],
          sum(a["exact"] for r in long["rows"] for a in r["answers"]),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=tuple(FAMILIES))
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--trial",choices=MODES,required=True)
    opt=cli.parse_args()
    run(opt.root,opt.family,opt.seed,opt.trial)
