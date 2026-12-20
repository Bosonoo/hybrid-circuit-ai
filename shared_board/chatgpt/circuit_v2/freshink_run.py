"""Repeat the locked SPINDLE exam, including previous skills and 1,536-tick recall."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,store
from freshink_load import prepared
from galley_measure import scope
from spindle_old import long_gap
from spindle_run import (noises,code,lock,TEMP,LIMIT,CAP,SALT,IDEAS,TYPES,TASKS,
                         conversation,singles,write)
from spindle_match import ARMS

VIEWS=("select","even")


def program():
    return dict(code(),**{k:digest(Path(__file__).with_name(k+".py")) for k in
                  ("freshink_run","freshink_load","spindle_old","galley_measure","carry_run")})


def previous(root,folder,reader,tag,mode,info):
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


def plan(arm,i,view,info):
    assert arm in ARMS and i in (1,2,3) and view in VIEWS
    rng=noises(i)
    return dict(model=arm[4:]+str(i),version=arm[:4],phase=view,seed=i,origin=info,
        choices=lock(),program=program(),raw=sha256(rng.numpy().tobytes()).hexdigest(),
        temp=TEMP,limit=LIMIT,cap=CAP,salt=SALT)


@torch.inference_mode()
def run(root,arm,i,view,portion):
    mode=arm[:4]
    tag=arm[4:]+str(i)
    where=root/("v2freshink"+view+arm+str(i))
    reader,port,info=prepared(root,tag,mode,view)
    where.mkdir(exist_ok=True)
    record=where/"settings.json"
    wanted=plan(arm,i,view,info)
    if record.exists():
        assert json.loads(record.read_bytes())==wanted
    else:
        store(record,wanted)
    rng=noises(i)
    for k in (*TYPES,*TASKS,"short","long","earlier"):
        if (portion=="text" and k not in IDEAS) or (portion=="other" and k in IDEAS):
            continue
        if k=="earlier":
            previous(root,where,reader,tag,mode,info)
            continue
        out=where/(k+".json")
        if out.exists():
            saved=json.loads(out.read_bytes())
            assert saved["config"]==digest(record) and saved["sha256"]==digest(where/(k+".private"))
            continue
        t=time.monotonic()
        answers=(conversation if k in IDEAS else singles)(reader,port.mask,rng,k)
        doc=write(where,k,answers,time.monotonic()-t)
        cols=("ok","needed","all_answers","switch","through") if k in IDEAS else ("passed",)
        print(view,arm,i,k,*[sum(r[c] for r in doc["rows"]) for c in cols],
              "of",len(answers),round(doc["seconds"],2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=ARMS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("view",choices=VIEWS)
    cli.add_argument("--portion",choices=("text","other","all"),default="all")
    opt=cli.parse_args()
    run(opt.root,opt.arm,opt.seed,opt.view,opt.portion)
