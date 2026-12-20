"""Matched name requests and unaltered earlier examinations for LONGVIEW.

Read and change state only for the explicitly named intervention tests.
The ordinary test uses the original inference functions without a hook.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,store,trace_tensor
from hinge_run import (lock,mark,seal,program as legacy,IDEAS,EXTRA,SETS,TASKS,TYPES,REPLIES,
         LIMIT,CAP,TEMP,SALT,turn,noises,assess,paired,transfer,conversation,singles,previous,replay,state_distance)
from refrain_run import decode_batch
from longview_cases import assessment,scenes,MODES,identity,QUESTIONS,DECIDE
from longview_load import prepared,ARMS,VIEWS

ALL=("original",*VIEWS)
PORTIONS={"names":MODES,"talk":SETS,"stories":(*IDEAS,*EXTRA),"other":(*TYPES,*TASKS,"earlier")}


def program():
    old=legacy()
    return dict(old,**{k:digest(Path(__file__).with_name(k+".py")) for k in
        ("longview_load","longview_cases","longview_cell","longview_run","longview_audit",
         "orchard_load","orchard_train","freshink_run") if k not in old})


def plan(arm,i,view,info):
    assert arm in ARMS and i in (1,2,3) and view in ALL
    return dict(model=arm[4:]+str(i),version=arm[:4],phase=view,seed=i,origin=info,
        choices=lock(),supplement=mark(),test=seal(),challenge=identity(),program=program(),
        raw=sha256(noises(i).numpy().tobytes()).hexdigest(),temp=TEMP,limit=LIMIT,cap=CAP,salt=SALT)


def fingerprint(state):
    h=sha256()
    for b in state:
        for v in b:
            trace_tensor(h,v)
    return h.hexdigest()


def manipulate(state,method):
    # Serialization cannot change the handoff. No symbol record is part of
    # the checkpoint. Keep the preserved tensor state immutable.
    assert method in MODES[1:]
    io=BytesIO()
    torch.save(state,io)
    io.seek(0)
    copy=torch.load(io,map_location="cpu",weights_only=True)
    assert fingerprint(copy)==fingerprint(state)
    z,*rest=copy[-1]
    assert z.shape==(12,128) and len(rest)==3
    if method=="erase":
        z=torch.zeros_like(z)
    elif method=="swap":
        z=z.index_select(0,torch.arange(len(z))^1)
    altered=copy[:-1]+((z,*rest),)
    assert fingerprint(copy[:-1]+(tuple(rest),))==fingerprint(state[:-1]+(state[-1][1:],))
    return altered


class Intervention:
    """Reproduce an ordinary decoder call. Change only the voltages selected for the experiment."""
    def __init__(self,reader,method):
        self.actor=reader
        self.decode=reader.decode
        self.method=method
        self.steps=0
        self.report={}
        self.active=torch.ones(12,dtype=torch.bool)

    def net(self,ids,state):
        self.steps+=1
        self.active=self.active&ids[:,0].ne(3)
        if self.steps==DECIDE:
            moved=manipulate(state,self.method)
            # The 96th choice must itself be text. Ended recipients stay
            # untouched, including anyone who just selected the end marker.
            z=torch.where(self.active[:,None],moved[-1][0],state[-1][0])
            moved=moved[:-1]+((z,*moved[-1][1:]),)
            self.report=dict(step=self.steps,live=int(self.active.sum()),before=fingerprint(state),after=fingerprint(moved),
                             different=int((moved[-1][0]!=state[-1][0]).any(-1).sum()))
            assert self.method!="sham" or self.report["before"]==self.report["after"]
            state=moved
        return self.actor.net(ids,state)


def reply(reader,mask,rng,probe,start):
    assistant=reader if probe=="untouched" else Intervention(reader,probe)
    generated,s=decode_batch(assistant,start,mask,rng,LIMIT,False)
    items=list(scenes())
    branch={"draft":generated}
    repeated=lambda k:[QUESTIONS[k]]*12
    branch["item"],s=turn(reader,mask,repeated(0),rng,s)
    branch["job"],s=turn(reader,mask,repeated(1),rng,s)
    saved=replay(s)
    for k in ("change","sham"):
        def perform(old):
            ack,t=turn(reader,mask,[d[k] for d in items],rng,old)
            prop,t=turn(reader,mask,repeated(2),rng,t)
            name,t=turn(reader,mask,repeated(3),rng,t)
            return (ack,prop,name),t
        res,out=perform(s)
        again,check=perform(replay(saved))
        assert res==again and state_distance(out,check)==state_distance(s,saved)==0
        for a,r in zip(("ack","prop","name"),res,strict=True):
            branch[k+"_"+a]=r
    assert list(branch)==["draft",*REPLIES]
    result=[{k:v[j] for k,v in branch.items()} for j in range(12)]
    return result,({} if probe=="untouched" else assistant.report)


def write(root,k,answers,elapsed,control):
    raw=json.dumps(answers,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
    txt=root/(k+".private")
    if txt.exists():
        assert txt.read_bytes()==raw
    else:
        with txt.open("xb") as f:
            f.write(raw)
    rows=assessment(k,answers) if k in MODES else assess(k,answers)
    doc=dict(mode=k,sha256=sha256(raw).hexdigest(),config=digest(root/"settings.json"),
             seconds=elapsed,rows=rows,control=control)
    store(root/(k+".json"),doc)
    return doc


def check_intervention(baseline,data,probe):
    assert probe in MODES
    if probe=="sham":
        assert baseline==data
    for x,y in zip(baseline,data,strict=True):
        assert x["draft"]["ids"][:DECIDE]==y["draft"]["ids"][:DECIDE]
        if len(x["draft"]["ids"])<DECIDE:
            assert x==y


def tasks(view,portion):
    names=sum(PORTIONS.values(),()) if portion=="all" else PORTIONS[portion]
    if view=="original":
        names=tuple(k for k in names if k=="untouched" or k in SETS)
    return names


@torch.inference_mode()
def run(root,arm,i,view,portion):
    reader,port,info=prepared(root,arm,i,view)
    folder=root/("v2longview"+view+arm+str(i))
    folder.mkdir(exist_ok=True)
    record=folder/"settings.json"
    cfg=plan(arm,i,view,info)
    audit=root/("v2longviewaudit"+str(i))/"settings.json"
    assert json.loads(audit.read_bytes())["active"]["oracle"]==cfg["challenge"]
    if record.exists():
        assert json.loads(record.read_bytes())==cfg
    else:
        store(record,cfg)
    rng=noises(i)
    start=original=None
    for k in tasks(view,portion):
        if k=="earlier":
            previous(root,folder,reader,arm[4:]+str(i),arm[:4],info)
            continue
        out=folder/(k+".json")
        if out.exists():
            prior=json.loads(out.read_bytes())
            assert prior["config"]==digest(record)
            assert prior["sha256"]==digest(folder/(k+".private"))
            continue
        before=time.monotonic()
        change={}
        if k in MODES:
            if start is None:
                start=reader.advance([[0,1,*reader.tokens(d["long"]),3,2] for d in scenes()])
                original=fingerprint(start[1])
            responses,change=reply(reader,port.mask,rng,k,start)
            assert original==fingerprint(start[1])
            if k!="untouched":
                baseline=json.loads((folder/"untouched.private").read_bytes())
                check_intervention(baseline,responses,k)
            if k in ("erase","swap"):
                sham=json.loads((folder/"sham.json").read_bytes())["control"]
                assert change.get("before")==sham.get("before")
        else:
            fn=paired if k in SETS else transfer if k in EXTRA else conversation if k in IDEAS else singles
            responses=fn(reader,port.mask,rng,k)
        doc=write(folder,k,responses,time.monotonic()-before,change)
        cols=(("mark","after900","other_late","through","all_answers") if k in MODES else
              ("initial","apply","leave","both","complete","strict") if k in SETS else
              ("ok","needed","all_answers","switch","through") if k in (*IDEAS,*EXTRA) else ("passed",))
        print(view,arm,i,k,*[sum(v[c] for v in doc["rows"]) for c in cols],
              "of",len(responses),round(doc["seconds"],2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=ARMS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("view",choices=ALL)
    cli.add_argument("--portion",choices=("all",*PORTIONS),default="all")
    run(**vars(cli.parse_args()))
