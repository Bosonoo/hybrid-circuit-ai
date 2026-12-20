"""NOTEPAD exam. No teacher display or answer is available during a physical visit."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from notepad_cases import (layout,ARMS,STYLES,VIEWS,UNKNOWN,SIZE,SEED,ROUTE,sig)
from notepad_cell import read_page,line,THRESHOLD,STEPS
from notepad_course import visible,verified,proof
from bookplate_run import fingerprint,equal,Reading,checkpoint,restore_state,codes,replay
from bookplate_cases import sheet
from ribbon_screen import write

MOTION=180
QUIET=32
EDITOR=6000
PARTS=("intro","write","edit","check","read","last","quiet","plain")
LIMIT=STEPS


def picture(image):
    return sha256(image.tobytes()).hexdigest()


def scene(record,part):
    # The visit number controls the random layout, independently of the
    # destination and intended word. All file interventions use identical UI.
    return layout(record["salt"],record["index"],PARTS.index(part))


def stimulus(world,actor,page=False):
    frame=world.frame()
    actual=read_page(actor.w,frame) if page else line(actor.w,frame,68)
    wanted=sheet(world.content) if page else world.message
    return int(actual is not None and np.array_equal(actual,codes(wanted)))


def trace(x):
    return sha256(np.ascontiguousarray(x,dtype="<f4").tobytes()).hexdigest()


def travel(world,actor,old):
    s=actor.ready(old)
    t0=fingerprint(s.page)
    first=world.frame()
    changed=replay(world)
    changed.content="Different piece of paper"
    changed.wish="Another field"
    changed.case.update(phrase="dummy",label="private")
    changed.changed=True
    assert np.array_equal(first,changed.frame())
    equal(actor.move(first,s),actor.move(changed.frame(),replay(s)))
    seen=stimulus(world,actor)
    actions=[]
    watch=0
    refresh=0
    arrival=-1
    page_seen=0
    paper=""
    match=None
    for k in range(MOTION*2):
        if k>=MOTION and (arrival<0 or k-arrival>=MOTION):
            break
        frame=world.frame()
        if world.viewing and not s.viewed:
            page_seen=stimulus(world,actor,True)
            paper=picture(frame)
        if k==4:
            match=replay((s,world))
        try:
            answer=actor.move(frame,s)
        except ValueError as ex:
            # A malformed document created by the writer is a failed
            # read. Never replace it with ideal lettering or a blank file.
            if not world.viewing or s.viewed or str(ex)!="unsupported word count":
                raise
            s=s._replace(closed=6)
            break
        if match is not None and 4<=k<14:
            last,copy=match
            assert np.array_equal(frame,copy.frame())
            other=actor.move(copy.frame(),last)
            equal(answer,other)
            copy.step(other[0])
            match=(other[1],copy)
            refresh+=1
        move,s=answer
        assert move.shape==(3,) and np.isfinite(move).all()
        actions.append(move)
        world.step(move)
        if world.viewing and arrival<0:
            arrival=k+1
            paper=picture(world.frame())
        if s.closed==1 and not world.down:
            watch+=1
            if watch==QUIET:
                break
        elif s.closed and not world.down:
            break
    entry=actor.join(world.frame(),s)
    scene=np.asarray(actions,dtype=np.float32)
    assert len(scene)==world.time
    record=dict(visible=picture(first),owner=seen,page=paper,light=page_seen,
            initial=s.light.tolist(),levels=s.levels.tolist(),first=s.first,choice=s.choice,
            closed=s.closed,view=int(s.viewed),buttons=list(world.choices),restored=refresh,
            loaded=int(entry is not None),page_calls=world.visits,quiet=watch,
            opened=world.opened,menu=len(scene),menu_held=int(world.down),menu_hits=world.attempts,
            raw=int((scene[:,2]>=.65).sum()),moving=int((np.linalg.norm(scene[:,:2],axis=1)>.1).sum()),
            before=t0,appeared=arrival,access=fingerprint(s.page),exit_screen=picture(world.frame()))
    return record,scene,s.page,entry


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


def replay_scene(bank,row,part,cursor,doc,actions,receipt,expected):
    # Independent of all policy code. Recreate the observable consequences
    # of the entire physical tape, including each pressed and released key.
    view=Reading(bank,scene(row,part),row[part],doc,cursor=cursor)
    assert picture(view.frame())==receipt["visible"]
    assert len(actions)==receipt["ticks"] and trace(actions)==receipt["moved"]
    for t,move in enumerate(actions,1):
        view.step(move)
        if t==receipt["appeared"]:
            assert picture(view.frame())==receipt["page"]
        if t==receipt["menu"]:
            assert view.opened==receipt["opened"] and view.choices==receipt["buttons"]
            assert picture(view.frame())==receipt["exit_screen"]
    assert picture(view.frame())==receipt["end"]
    assert view.text==expected and sha256(expected.encode("ascii")).hexdigest()==receipt["output"]
    assert len(expected)==receipt["ink"]
    values=dict(pressed=view.attempts,applied=view.applied,submitted=int(view.done),
                held=int(view.down),dropped=view.dropped,missed=view.missed,
                wrong=view.wrong_field,early=view.early,double=view.double,typed=view.typed)
    assert list(values.values())==[receipt[k] for k in
              ("presses","applied","submitted","down","dropped","misses","wrong","early","double","typed")]
    assert receipt["page_calls"]==view.visits
    if view.done:
        assert view.send==expected
    return (view.x,view.y),(view.text if view.opened==0 and view.done else doc)


def propose(actor,history):
    # The diagnostic uses its own chosen pieces, never teacher prefixes.
    x=torch.tensor([[2]])
    answers=[]
    for j in range(LIMIT):
        logits,history=actor.net(x,history)
        item=int(logits[0,0].masked_fill(~actor.port.mask,-torch.inf).argmax())
        if item==3:
            return "".join(answers),True
        a=actor.port.output[item]
        answers.extend("\n" if v==97 else chr(int(v)+32) for v in a)
        x=torch.tensor([[item]])
    return "".join(answers),False


def assisted(actor,bank,record):
    # Examiner actions are allowed only for this diagnostic. No assisted
    # history is serialised for, or linked to, the physical visit.
    def receive(previous,part,page=None):
        current=visible(actor,bank,scene(record,part),record[part] if page is None else page,
                        page is not None)
        answer,h=actor.net.scan(current,previous,page is not None)
        return answer,h
    def observe(previous,part,expected=None,page=None):
        level,h=receive(previous,part,page)
        log=dict(level=level.tolist())
        if expected is not None:
            log["actual"],log["end"]=propose(actor,h)
            for q in [2,*actor.port.encode(codes(expected)),3]:
                _,h=actor.net(torch.tensor([[q]]),h)
        return log,h
    def view(label):
        if label=="blank":
            return ""
        return record["origin"] if label=="own" else record["other"]
    records={}
    records["intro"],h=observe((),"intro")
    records["write"],h=observe(h,"write",record["origin"])
    records["edit"],h=observe(h,"edit")
    records["check"],_=observe(h,"check",record["current"])
    records["read"],start=observe(h,"read")
    for option in VIEWS:
        page=view(option)
        records[option],after=observe(start,"read",page or UNKNOWN,page)
        records[option+"_last"],_=observe(after,"last",record["current"])
    for c in ("quiet","plain"):
        records[c],_=observe((),c)
    return records
