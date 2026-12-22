"""JOINLINE. A committed document loads only after a released Write press.

The original Editor.step processes the initial buffer when a click loads it.
Every subsequent edit is a keystroke that survives the ordinary echo channel.
"""
from pathlib import Path
import sys
import numpy as np
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pageflip_world import (Volume,scene,travel,write,QUIET,picture,trace,EDITOR,LIMIT,
                             fingerprint,checksum)


class Buffer(Volume):
    def __init__(self,bank,case,message,doc,cursor,start,exposed,append):
        super().__init__(bank,case,message,exposed,cursor,start,False)
        self.previous=doc
        self.append=append
        self.old=""
        self.loaded_at=-1

    def click(self,key):
        opening=self.opened<0
        super().click(key)
        if opening and self.opened==0 and self.append:
            assert not self.text and not self.history and not self.pending and self.loaded_at<0
            # This loads content already on disk. It does not generate an input event.
            self.old=self.previous
            self.text=self.old
            self.loaded_at=self.time

    def suffix(self):
        assert self.text.startswith(self.old)
        new=self.text[len(self.old):]
        assert len(self.history)==len(new)==self.typed-self.dropped-len(self.pending)
        assert all(x>self.loaded_at for x in self.history)
        return new

    def proof(self):
        return dict(loaded=self.loaded_at,old=len(self.old),prefix=checksum(self.old),
                  displayed=checksum(self.text),present=len(self.text),edits=len(self.history),
                  release=self.release or 0,kept=int(self.text.startswith(self.previous)),
                  initial=checksum(self.previous),actual=checksum(self.send if self.done and self.opened==0
                  else self.previous))


def perform(actor,bank,record,part,carry,doc,exposed,append,start):
    old,cursor=carry if carry is not None else (None,None)
    world=Buffer(bank,scene(record,part),record[part],doc,cursor,start,exposed,append)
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
    text=world.suffix()
    record0=dict(**score,sights=world.sights,typed=world.typed,applied=world.applied,misses=world.missed,
         submitted=int(world.done),dropped=world.dropped,wrong=world.wrong_field,
         early=world.early,double=world.double,down=int(world.down),ticks=len(actions),
         presses=world.attempts,total_raw=int((actions[:,2]>=.65).sum()),
         ink=len(text),evidence=world.proof(),complete=int(ready),review=fingerprint(after),
         end=picture(world.frame()),moved=trace(actions),
         output=sha256(text.encode("ascii")).hexdigest(),delivery=delivery)
    return ((after,(world.x,world.y)) if ready else None),private,text,actions,record0


def replay_scene(bank,row,part,cursor,doc,exposed,append,actions,receipt,expected,start):
    # Independent of all policy code. Recreate the observable consequences
    # of the entire physical tape, including each pressed and released key.
    view=Buffer(bank,scene(row,part),row[part],doc,cursor,start,exposed,append)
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
    assert view.proof()==receipt['evidence']
    assert view.suffix()==expected and sha256(expected.encode("ascii")).hexdigest()==receipt["output"]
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
        assert view.send==view.text
    return (view.x,view.y),(view.text if view.opened==0 and view.done else doc)
