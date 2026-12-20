"""ORCHARD. Unassisted transfer requests, SPINDLE main deck and retention."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,store
from orchard_load import prepared
from spindle_run import (noises,code,lock,TEMP,LIMIT,CAP,SALT,IDEAS,TYPES,TASKS,
                         conversation,singles)
from spindle_match import ARMS


from freshink_run import previous
from orchard_cases import extra,mark,PROMPTS
from spindle_run import REPLIES,turn,replay,state_distance,score,assess as classic

VIEWS=("plain","rival")
ALL=("original",*VIEWS)
EXTRA=("xshort","xlong")
QUESTION,JOB,PROP,NAME=PROMPTS


def program():
    return dict(code(),**{k:digest(Path(__file__).with_name(k+".py")) for k in
           ("orchard_run","orchard_cases","orchard_load","freshink_run","spindle_load",
            "spindle_old","galley_measure","carry_run")})


def transfer(reader,mask,rng,mode):
    cast=list(extra())
    def repeated(prompt):
        return [prompt]*12
    replies={}
    replies["draft"],s=turn(reader,mask,[v[mode[1:]] for v in cast],rng,draft=True)
    replies["item"],s=turn(reader,mask,repeated(QUESTION),rng,s)
    replies["job"],s=turn(reader,mask,repeated(JOB),rng,s)
    saved=replay(s)
    assert state_distance(saved,s)==0
    for k in ("change","sham"):
        def continuation(state):
            ack,t=turn(reader,mask,[d[k] for d in cast],rng,state)
            prop,t=turn(reader,mask,repeated(PROP),rng,t)
            name,t=turn(reader,mask,repeated(NAME),rng,t)
            return (ack,prop,name),t
        result,end=continuation(s)
        twin,again=continuation(replay(saved))
        assert result==twin and state_distance(end,again)==0 and state_distance(s,saved)==0
        for a,r in zip(("ack","prop","name"),result,strict=True):
            replies[k+"_"+a]=r
    assert list(replies)==["draft",*REPLIES]
    return [{k:v[j] for k,v in replies.items()} for j in range(12)]


def assess(mode,answers):
    if mode not in EXTRA:
        return classic(mode,answers)
    rows=[]
    for j,(item,d) in enumerate(zip(extra(),answers,strict=True)):
        r=d["draft"]
        row=dict(mode=mode,index=j,stopped_reply=int(r["reason"]=="end"),pieces=len(r["ids"]),
                 blocked=sum(t["blocked"] for t in d.values()),proof=sha256(r["text"].encode()).hexdigest())
        row.update(score(item,mode[1:],d))
        rows.append(row)
    return rows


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
        choices=lock(),supplement=mark(),program=program(),raw=sha256(rng.numpy().tobytes()).hexdigest(),
        temp=TEMP,limit=LIMIT,cap=CAP,salt=SALT)


@torch.inference_mode()
def run(root,arm,i,view,portion):
    mode=arm[:4]
    tag=arm[4:]+str(i)
    where=root/("v2orchard"+view+arm+str(i))
    if view=="original":
        assert portion=="extra"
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
    tasks=dict(text=IDEAS,extra=EXTRA,other=(*TYPES,*TASKS,"earlier"))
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
        fn=transfer if k in EXTRA else conversation if k in IDEAS else singles
        answers=fn(reader,port.mask,rng,k)
        doc=write(where,k,answers,time.monotonic()-t)
        cols=("ok","needed","all_answers","switch","through") if k in (*IDEAS,*EXTRA) else ("passed",)
        print(view,arm,i,k,*[sum(r[c] for r in doc["rows"]) for c in cols],
              "of",len(answers),round(doc["seconds"],2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=ARMS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("view",choices=ALL)
    cli.add_argument("--portion",choices=("text","other","extra","all"),default="all")
    opt=cli.parse_args()
    run(opt.root,opt.arm,opt.seed,opt.view,opt.portion)
