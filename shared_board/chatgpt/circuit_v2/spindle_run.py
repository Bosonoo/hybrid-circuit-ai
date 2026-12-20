"""SPINDLE direct, mixed, first-response exam. No teacher answer is fed back."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_cases import (QUESTION,JOB,PROP,NAME,SALT,TEMP,LIMIT,CAP,REPLIES,IDEAS,TYPES,TASKS,
                           score,single,control,works,problems,lock)
from refrain_run import decode_batch
from refrain_load import fitted
from book_train import store,digest
from galley_run import replay,state_distance

FAMILIES=("briefbase","equalres","balladlarge")
MODES=("bare","once")


def code():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("spindle_run","spindle_cases","refrain_run","refrain_cases","refrain_load",
             "book_reply","galley_run","ribbon_port")}


def noises(seed):
    rng=torch.Generator().manual_seed(SALT+seed)
    return torch.rand(LIMIT,6,generator=rng,dtype=torch.float64).repeat_interleave(2,dim=1)


def filekey(f,i,mode,when):
    assert f in FAMILIES and i in (1,2,3) and mode in MODES
    assert mode=="bare" or f=="balladlarge"
    assert when in ("prior","after")
    return "v2spindle"+when+mode+f+str(i)


def turn(reader,mask,requests,rng,state=None,draft=False):
    assert len(requests)==12
    head=[0,1] if state is None else [1]
    x=reader.advance([[*head,*reader.tokens(q),3,2] for q in requests],state)
    return decode_batch(reader,x,mask,rng,LIMIT if draft else CAP,not draft)


def conversation(reader,mask,rng,mode):
    cast=list(works())
    def repeated(prompt):
        return [prompt]*12
    replies={}
    replies["draft"],s=turn(reader,mask,[v[mode] for v in cast],rng,draft=True)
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


def singles(reader,mask,rng,mode):
    if mode in TYPES:
        cases=[v[mode] for v in works()]
    else:
        cases=[v["prompt"] for v in problems() if v["task"]==mode]
    assert len(cases) in (12,120)
    answers=[]
    for start in range(0,len(cases),12):
        out,_=turn(reader,mask,cases[start:start+12],rng)
        answers.extend(dict(reply=x) for x in out)
    return answers


def assess(mode,answers):
    rows=[]
    if mode in IDEAS or mode in TYPES:
        data=list(works())
    else:
        data=[r for r in problems() if r["task"]==mode]
    for j,(item,d) in enumerate(zip(data,answers,strict=True)):
        r=d["draft" if mode in IDEAS else "reply"]
        row=dict(mode=mode,index=j,stopped_reply=int(r["reason"]=="end"),pieces=len(r["ids"]),
                 blocked=sum(t["blocked"] for t in d.values()),proof=sha256(r["text"].encode()).hexdigest())
        if mode in IDEAS:
            row.update(score(item,mode,d))
        elif mode in TYPES:
            row["passed"]=control(item,mode,r)
        else:
            row["passed"]=single(r,item["expected"])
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


@torch.inference_mode()
def run(root,f,i,mode,when,portion):
    where=root/filekey(f,i,mode,when)
    where.mkdir(exist_ok=True)
    tag=f+str(i)
    if when=="prior":
        reader,port,info=fitted(root,tag,mode)
    else:
        from spindle_load import prepared
        reader,port,info=prepared(root,tag,mode)
    rng=noises(i)
    plan=dict(model=tag,version=mode,phase=when,seed=i,origin=info,choices=lock(),program=code(),
              raw=sha256(rng.numpy().tobytes()).hexdigest(),temp=TEMP,limit=LIMIT,cap=CAP,salt=SALT)
    record=where/"settings.json"
    if record.exists():
        assert json.loads(record.read_bytes())==plan
    else:
        store(record,plan)
    for k in (*TYPES,*TASKS,"short","long"):
        if portion=="text" and k not in IDEAS or portion=="other" and k in IDEAS:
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
        print(where.name,k,*[sum(r[c] for r in doc["rows"]) for c in cols],
              "of",len(answers),round(doc["seconds"],2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("mode",choices=MODES)
    cli.add_argument("when",choices=("prior","after"))
    cli.add_argument("--portion",choices=("text","other","all"),default="all")
    a=cli.parse_args()
    run(a.root,a.family,a.seed,a.mode,a.when,a.portion)
