"""AUTHORSDESK. Pixel and physical event test in the same local simulator as CARRYONR."""
from pathlib import Path
import sys
import time
from hashlib import sha256
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorsdesk_build as build
from authorsdesk_build import (task,keep,read,digest,signature,atomic,initialize,folder)
from notepad_desk import (Reading,scene,travel,write,QUIET,picture,trace,
                         checkpoint,restore_state,fingerprint,replay_scene)

# Only the examiner has these timeouts. Identical no matter which editor or request.
LIMIT=task.LIMIT
EDITOR=task.EDITOR


# The NOTEPAD visit, lifted here to increase its fixed budget without changing old tests.
def perform(actor,bank,record,part,carry,doc):
    old,cursor=carry if carry is not None else (None,None)
    world=Reading(bank,scene(record,part),record[part],doc,cursor=cursor)
    score,actions,prior,entry=travel(world,actor,old)
    ready=False
    after=prior
    private=doc
    if entry is not None:
        after,moves,delivery=write(actor,entry,world,EDITOR,part,LIMIT-1)
        actions=np.concatenate((actions,moves))
        delivery["draws"]+=1
        assert delivery["draws"]<=LIMIT
        ready=bool(delivery["clean"] and world.send==world.text and after.opening and
                   not world.double and after.memory.retries==world.dropped)
        if world.opened==0 and world.done:
            private=world.text
    else:
        delivery=dict(clean=0,submitted=0,used=0,draws=0,retries=0,restart=0,
                   withdrawn=0,after=0,exhausted=0,fault=0)
        ready=score["closed"]==1 and score["quiet"]==QUIET and not world.down
    assert len(actions)==world.time
    record0=dict(**score,typed=world.typed,applied=world.applied,misses=world.missed,
         submitted=int(world.done),dropped=world.dropped,wrong=world.wrong_field,
         early=world.early,double=world.double,down=int(world.down),ticks=len(actions),
         presses=world.attempts,total_raw=int((actions[:,2]>=.65).sum()),
         ink=len(world.text),complete=int(ready),review=fingerprint(after),
         end=picture(world.frame()),moved=trace(actions),
         output=sha256(world.text.encode("ascii")).hexdigest(),delivery=delivery)
    return ((after,(world.x,world.y)) if ready else None),private,world.text,actions,record0


def checksum(text):
    return sha256(text.encode("ascii")).hexdigest()


def persist(path,text,actions,save,carry):
    out=path.with_suffix(".private")
    tape=path.with_suffix(".npy")
    if not out.exists():
        atomic(out,lambda p:p.write_bytes(text.encode("ascii")))
    assert checksum(text)==digest(out)
    def write_tape(p):
        with p.open("xb") as stream:
            np.save(stream,actions,allow_pickle=False)
    if not tape.exists():
        atomic(tape,write_tape)
    assert np.array_equal(np.load(tape,allow_pickle=False),actions)
    ck=checkpoint(path.with_suffix(".pt"),carry) if save and carry is not None else ""
    return dict(body=digest(out),tape=digest(tape),state=ck)


def collect(path,row,load=read):
    saved=load(path)
    expected=path.with_suffix(".private")
    tape=path.with_suffix(".npy")
    assert digest(expected)==saved["body"]==saved["record"]["output"]
    assert digest(tape)==saved["tape"]
    if saved["state"]:
        assert digest(path.with_suffix(".pt"))==saved["state"]
    text=expected.read_bytes().decode("ascii")
    actions=np.load(tape,allow_pickle=False)
    rec=saved["record"]
    assert actions.shape==(rec["ticks"],3) and np.isfinite(actions).all()
    assert trace(actions)==rec["moved"] and len(text)==rec["ink"]
    assert rec["total_raw"]==int((actions[:,2]>=.65).sum())
    assert saved["message"]==checksum(row[saved["part"]])
    return saved,text,actions


class Experiment:
    def __init__(self,h,a,i,phase):
        self.p=folder(h,a,i)
        cfg,self.actors,self.tiles=build.construct(h,a,i)
        self.seed=i
        self.phase=phase
        assert read(self.p/"settings.json")==cfg
        pre=read(self.p/"check.json")
        assert pre["config"]==signature(cfg) and sum(t["equal"] for t in pre["checks"])>=12
        self.seal=keep(self.p/"method.json",dict(config=digest(self.p/"settings.json"),
            check=digest(self.p/"check.json"),files=build.files(("authorsdesk_run",))))
        self.done={}
        self.started=time.monotonic()

    def play(self,j,d,key,part="intro",parent=None,mode="own",swap="",kind="change"):
        r=task.row(j,d,kind)
        if part=="intro":
            assert parent is None and mode=="own"
            actor=self.actors["own"]
            page=actor.birth()._replace(rng=initialize(task.stream(self.seed,j,d)))
            carry,doc=(page,None),""
        else:
            if parent is None or parent[0] is None:
                return None
            carry,doc=parent
        if mode in ("blank","swap"):
            doc="" if mode=="blank" else swap
        actor=self.actors[mode if mode in ("deny","forced") else "own"]
        state,cursor=carry
        label="visit%d_%d_%s"%(j,d,key)
        path=self.p/(label+".json")
        info=dict(method=self.seal,part=part,mode=mode,case=j,draw=d,
             message=checksum(r[part]),source=checksum(doc),start=list(cursor) if cursor else None)
        save=key in ("intro","check")
        start=fingerprint(state)
        # During a fresh restart restore the actual physical draft contact. Re-execute
        # all subsequent decisions, including the interruption, with no answer replay.
        if path.exists() and save and (self.phase!="restart" or key=="intro"):
            entry,text,tape=collect(path,r)
            assert all(entry[k]==v for k,v in info.items())
            rec=entry["record"]
            after=restore_state(path.with_suffix(".pt")) if entry["state"] else None
            assert bool(rec["complete"])==(after is not None)
            nextdoc=text if rec["opened"]==0 and rec["submitted"] else doc
        else:
            assert self.phase!="restart" or path.exists()
            after,nextdoc,text,tape,rec=perform(actor,self.tiles,r,part,carry,doc)
            payload=persist(path,text,tape,save,after)
            entry=dict(**payload,record=rec,**info)
            keep(path,entry)
        assert start==rec["before"]==fingerprint(state)
        end,verified=replay_scene(self.tiles,r,part,cursor,doc,tape,rec,text)
        assert verified==nextdoc
        if after is not None:
            assert end==after[1] and rec["review"]==fingerprint(after[0])
        self.done[label]=digest(path)
        print(label,rec["opened"],rec["page_calls"],rec["ticks"],rec["ink"],
            rec["complete"],rec["delivery"]["exhausted"],round(time.monotonic()-self.started,2),flush=True)
        return after,nextdoc

    def full(self,j):
        assert j in (0,1)
        starts=[self.play(j,d,"intro") for d in (0,1)]
        for d,base in enumerate(starts):
            aside=self.play(j,d,"check","check",base)
            for part in task.REQUESTS:
                for mode in task.MODES:
                    twin=starts[1-d][1]
                    result=self.play(j,d,part+"_"+mode,part,aside,mode,twin)
                    if mode=="own" and part=="read":
                        run=self.play(j,d,"resume","write",result)
                        self.play(j,d,"quiet","quiet",run)
            for k in ("keep","change"):
                event=self.play(j,d,k,"edit",base,kind=k)
                for mode in ("own","deny","blank","forced"):
                    self.play(j,d,k+"_"+mode,"read",event,mode,kind=k)

    def run(self):
        if self.phase in ("pilot","all","restart"):
            for j in (2,3,4):
                self.play(j,0,"intro")
            self.play(0,0,"intro")
        if self.phase=="pilot":
            return
        if self.phase in ("all","restart"):
            for j in range(2):
                self.full(j)
            result=dict(method=self.seal,receipts=self.done)
            keep(self.p/"result.json",result)
            if self.phase=="restart":
                keep(self.p/"restart.json",dict(result=digest(self.p/"result.json"),
                       replay=len(self.done),restored=1))
        else:
            raise ValueError(self.phase)


if __name__=="__main__":
    with torch.no_grad():
        Experiment(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4]).run()
