"""HINGE. Later consequences of opposed requests in a running session."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,store
from hinge_load import prepared
from spindle_run import (noises,code,lock,TEMP,LIMIT,CAP,SALT,IDEAS,TYPES,TASKS,
                         conversation,singles)
from spindle_match import ARMS


from freshink_run import previous
from orchard_cases import extra,mark,PROMPTS
from hinge_cases import SETS,rows as cases,score as measure,lock as seal
from orchard_run import transfer,assess as legacy
from spindle_run import REPLIES,turn,replay,state_distance,score,assess as classic

VIEWS=("plain","rival")
ALL=("original",*VIEWS)
EXTRA=("xshort","xlong")
QUESTION,JOB,PROP,NAME=PROMPTS


def program():
    return dict(code(),**{k:digest(Path(__file__).with_name(k+".py")) for k in
           ("hinge_run","hinge_load","hinge_cases","orchard_run","orchard_cases","freshink_run","spindle_load",
            "spindle_old","galley_measure","carry_run")})


def paired(reader,mask,rng,mode):
    data=list(cases(mode))
    answers=[]
    for j in range(0,len(data),12):
        batch=data[j:j+12]
        qs=lambda k:[d[k] for d in batch]
        op,s=turn(reader,mask,qs("opening"),rng,draft=mode=="draft")
        held=replay(s)
        result=[dict(open=r) for r in op]
        for task in ("apply","leave"):
            def proceed(t):
                decision,t=turn(reader,mask,qs(task),rng,t)
                value,t=turn(reader,mask,qs("asked"),rng,t)
                rest,t=turn(reader,mask,qs("spare"),rng,t)
                return list(zip(decision,value,rest,strict=True)),t
            responses,end=proceed(s)
            assert state_distance(s,held)==0
            if j==0:
                duplicate,other=proceed(replay(held))
                assert responses==duplicate and state_distance(end,other)==0
            for row,reply in zip(result,responses,strict=True):
                row[task]=list(reply)
        answers.extend(result)
    return answers


def assess(mode,answers):
    if mode in SETS:
        return [measure(d,mode,a) for d,a in zip(cases(mode),answers,strict=True)]
    return legacy(mode,answers)


def write(root,mode,answers,elapsed):
    raw=json.dumps(answers,separators=(",",":"),ensure_ascii=True).encode()
    txt=root/(mode+".private")
    if txt.exists():
        assert txt.read_bytes()==raw
    else:
        with txt.open("xb") as f:
            f.write(raw)
    rows=assess(mode,answers)
    doc=dict(mode=mode,sha256=sha256(raw).hexdigest(),config=digest(root/"settings.json"),
             seconds=elapsed,rows=rows)
    store(root/(mode+".json"),doc)
    return doc


def plan(arm,i,view,info):
    assert arm in ARMS and i in (1,2,3) and view in ALL
    rng=noises(i)
    return dict(model=arm[4:]+str(i),version=arm[:4],phase=view,seed=i,origin=info,
        choices=lock(),supplement=mark(),test=seal(),program=program(),raw=sha256(rng.numpy().tobytes()).hexdigest(),
        temp=TEMP,limit=LIMIT,cap=CAP,salt=SALT)


@torch.inference_mode()
def run(root,arm,i,view,portion):
    mode=arm[:4]
    tag=arm[4:]+str(i)
    where=root/("v2hinge"+view+arm+str(i))
    if view=="original":
        assert portion=="direct"
        from spindle_load import prepared as parent
        reader,port,info=parent(root,tag,mode)
    else:
        reader,port,info=prepared(root,tag,mode,view)
    where.mkdir(exist_ok=True)
    record=where/"settings.json"
    wanted=plan(arm,i,view,info)
    if record.exists():
        assert json.loads(record.read_bytes())==wanted
    else:
        store(record,wanted)
    rng=noises(i)
    tasks=dict(direct=SETS,text=IDEAS,extra=EXTRA,other=(*TYPES,*TASKS,"earlier"))
    for k in (sum(tasks.values(),()) if portion=="all" else tasks[portion]):
        if k=="earlier":
            previous(root,where,reader,tag,mode,info)
            continue
        out=where/(k+".json")
        if out.exists():
            saved=json.loads(out.read_bytes())
            assert saved["config"]==digest(record) and saved["sha256"]==digest(where/(k+".private"))
            continue
        t=time.monotonic()
        fn=paired if k in SETS else transfer if k in EXTRA else conversation if k in IDEAS else singles
        answers=fn(reader,port.mask,rng,k)
        doc=write(where,k,answers,time.monotonic()-t)
        cols=("initial","apply","leave","both","complete","strict") if k in SETS else ("ok","needed","all_answers","switch","through") if k in (*IDEAS,*EXTRA) else ("passed",)
        print(view,arm,i,k,*[sum(r[c] for r in doc["rows"]) for c in cols],
              "of",len(answers),round(doc["seconds"],2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=ARMS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("view",choices=ALL)
    cli.add_argument("--portion",choices=("direct","text","other","extra","all"),default="all")
    opt=cli.parse_args()
    run(opt.root,opt.arm,opt.seed,opt.view,opt.portion)
