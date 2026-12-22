"""PAGEFLIP. The marked simulator has two fixed views and one repeatable Files control."""
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pageflip_cases import panes
from serialdesk_run import (Reading,scene,travel,write,QUIET,picture,trace,EDITOR,LIMIT,
                             fingerprint,checksum)


class Volume(Reading):
    def __init__(self,bank,case,message,doc,cursor,start,swap):
        super().__init__(bank,case,message,doc,cursor=cursor)
        assert start in (0,1)
        self.pages=panes(doc)
        self.start=start
        self.label_flip=bool(swap)
        self.place=-1
        self.sights=[]

    def click(self,key):
        files=self.opened<0 and self.labels[key-100]==2
        super().click(key)
        if files:
            self.place=self.start if self.place<0 else 1-self.place
            self.content=self.pages[self.place]
            self.changed=True
            self.sights.append(dict(tick=self.time,page=self.place,picture=picture(self.frame()),
                                    source=checksum(self.content)))

    def render(self):
        out=super().render()
        if self.viewing and self.opened<0 and not self.withdrawn and not self.done:
            self.label(out,88,14,str(1+(self.place^self.label_flip)))
        return out


def perform(actor,bank,record,part,carry,doc,start,swap):
    old,cursor=carry if carry is not None else (None,None)
    world=Volume(bank,scene(record,part),record[part],doc,cursor,start,swap)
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
    record0=dict(**score,sights=world.sights,typed=world.typed,applied=world.applied,misses=world.missed,
         submitted=int(world.done),dropped=world.dropped,wrong=world.wrong_field,
         early=world.early,double=world.double,down=int(world.down),ticks=len(actions),
         presses=world.attempts,total_raw=int((actions[:,2]>=.65).sum()),
         ink=len(world.text),complete=int(ready),review=fingerprint(after),
         end=picture(world.frame()),moved=trace(actions),
         output=sha256(world.text.encode("ascii")).hexdigest(),delivery=delivery)
    return ((after,(world.x,world.y)) if ready else None),private,world.text,actions,record0


def replay_scene(bank,row,part,cursor,doc,actions,receipt,expected,start,swap):
    # Independent of all policy code. Recreate the observable consequences
    # of the entire physical tape, including each pressed and released key.
    view=Volume(bank,scene(row,part),row[part],doc,cursor,start,swap)
    assert picture(view.frame())==receipt["visible"]
    assert len(actions)==receipt["ticks"] and trace(actions)==receipt["moved"]
    for t,move in enumerate(actions,1):
        view.step(move)
        if t==receipt["appeared"]:
            assert view.sights[0]["tick"]==t and receipt["sights"][0]==view.sights[0]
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
    assert receipt["page_calls"]==view.visits and receipt["sights"]==view.sights
    if view.sights and receipt["view"]:
        assert receipt["page"]==view.sights[-1]["picture"]
    if view.done:
        assert view.send==expected
    return (view.x,view.y),(view.text if view.opened==0 and view.done else doc)
