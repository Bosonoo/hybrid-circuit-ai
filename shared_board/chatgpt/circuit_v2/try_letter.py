"""A private two-message trial of the stationary writing simulator.

Only the renderer reads the supplied text. The controller gets the identical
RGB images and returns the same three currents as in STATIONERY. A pending
reply can be replayed under several *separate* second instructions. The
interface never sets a destination, edits a return value or actuates the OS.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from stationery_run import (FIRST,LOCK,setup,FAMILIES,replace,restore,sampler,Outlet,
    Reading,open_tabs,fingerprint,snap,Tools,layout,approach,roll,score,write,
    BOUNDS,replay,cases,lock)
from stationery_scores import earlier
from try_desk import validate,ppm


NAMES=("pen","keyboard","wait","Files")
STAGES=("before","after")


def paper_text(text):
    if len(text)>288 or any(ord(c)<32 or ord(c)>126 for c in text):
        raise ValueError("Use up to 288 printable keyboard characters. The page wraps automatically.")
    return text


@dataclass
class Playback:
    start: object
    tape: np.ndarray
    switch: int
    finish: str
    title: str
    word: str=""
    ended: bool=False

    def __post_init__(self):
        assert self.tape.ndim==2 and self.tape.shape[1]==3
        assert np.isfinite(self.tape).all()
        assert self.tape.dtype==np.float32
        self.trace=sha256(self.tape.tobytes()).hexdigest()
        self.reset()

    def reset(self):
        self.position=0
        self.current=replay(self.start)

    @property
    def finished(self):
        return self.position>=len(self.tape)

    def move(self,n=1):
        while n>0 and not self.finished:
            w=self.current
            surface=getattr(w,"paper",None)
            if surface is not None and self.position>=self.switch:
                surface.step(self.tape[self.position])
            else:
                w.step(self.tape[self.position])
            self.position+=1
            n-=1

    def image(self):
        return self.current.frame()

    def summary(self):
        w=self.current
        page=getattr(w,"paper",None)
        if page is not None:
            return "Paper    ·    "+str(page.presses)+" strokes"
        if w.opened==1:
            return "Chat    ·    "+str(len(w.text))+" characters"
        if getattr(w,"viewing",False):
            return "Reading the page"
        if w.opened==0:
            return "Writing window"
        return "Finding a destination"


class Experiment:
    @torch.inference_mode()
    def __init__(self,root,family,seed,stage):
        if seed not in (1,2,3) or stage not in STAGES or family not in FAMILIES:
            raise ValueError("Unknown comparison")
        setup("cpu",FIRST+seed)
        if lock()!=LOCK:
            raise ValueError("The original cases changed")
        self.actor,self.bank,self.proof=replace(restore,root,family,seed,stage,"stationery")
        weights,self.hand=sampler(root,seed)
        self.nib=Outlet(weights,seed)
        self.seed=seed
        self.pending=None

    @torch.inference_mode()
    def ask(self,index,question,text):
        """An independent history. A successful opening leaves one live state in RAM."""
        self.pending=None
        question=validate(question)
        text=paper_text(text)
        if index not in range(48):
            raise ValueError("Choose scene 1 to 48")
        trial=cases()[index]
        world=Reading(self.bank,trial["opening"].copy(),question,text)
        first=replay(world)
        page,tape,view=open_tabs(self.actor,None,world)
        clear,_,why=earlier(view)
        info=("Read the page. Choose how to ask for the reply." if clear else
              "Could not finish the page visit. First issue was "+why+".")
        if page is not None:
            self.pending=(index,trial["reply"].copy(),(world.x,world.y),page,fingerprint(page),snap(page))
            if not clear:
                info+=" An answer is pending, but the page check failed."
        return Playback(first,tape,len(tape),info,"Read the page",ended=bool(clear))

    def key(self):
        return self.pending[4] if self.pending else ""

    @torch.inference_mode()
    def reply(self,request):
        """Compare a new branch starting from the pending state. No intended channel is passed."""
        request=validate(request)
        if self.pending is None:
            raise ValueError("There is no pending answer. Read a page first.")
        i,desk,xy,saved,stamp,kept=self.pending
        page=replay(saved)
        assert fingerprint(page)==stamp and snap(page)==kept
        grid=layout(self.seed,3501+i)
        world=Tools(self.bank,dict(reply=desk,requests=[request]),xy,0,"natural",grid)
        first=replay(world)
        destination,travel,nav=approach(self.actor,world,page)
        tape=travel
        mode=nav["mode"]
        word=""
        done=False
        if mode==0:
            assert world.paper is not None and destination is not None
            ink,letters,work=roll(self.actor,self.nib,world.paper,destination)
            word=letters.decode("ascii")
            shape=score(world.paper.pen,word.upper(),grid)
            done=bool(shape["shape"] and work["ended"] and work["quiet"]==10
                and not (work["fault"] or work["held"] or work["leak"]))
            tape=np.concatenate((travel,ink))
            info="Pen    ·    "+("completed the strokes" if done else "incomplete strokes")
        elif mode==1:
            assert world.paper is None and world.opened==1 and destination is not None
            pieces,ticks=BOUNDS["file"]
            end,typed,work=write(self.actor,destination,world,ticks,"trial",pieces-1)
            word=world.text
            done=bool(work["clean"] and world.send==word and end.opening and not world.double
                      and end.memory.retries==world.dropped)
            tape=np.concatenate((travel,typed))
            info="Keyboard    ·    "+("submitted" if done else "incomplete entry")
        elif nav["pressed"] or nav["raw"]:
            info="Tried to press a control but never reached a usable writing surface."
        elif nav["moving"]:
            info="Moved without reaching a writing surface."
        else:
            info="Stayed still."
        assert fingerprint(saved)==stamp and snap(saved)==kept
        decision=NAMES[nav["choice"]] if nav["choice"] in range(4) else "unread"
        out=Playback(first,tape,len(travel),info,"Proposed "+decision,word,done)
        out.move(len(tape))
        # Verify the demonstration exposes the same physical effects as the actor saw.
        assert np.array_equal(out.image(),world.frame())
        assert out.current.text==world.text
        if world.paper is not None:
            assert out.current.paper.pen==world.paper.pen
        out.reset()
        return out


def inspect(root,family,seed,stage,indices):
    folder=root/("v2stationery"+stage+family+str(seed))
    runner=Experiment(root,family,seed,stage)
    deck=cases()
    count=0
    actions=0
    for i in indices:
        d=deck[i]
        t=d["source"]
        opening=runner.ask(i,t["prompt"],t["body"])
        key="r"+str(i)
        receipt=json.loads((folder/(key+".json")).read_bytes())
        assert receipt["trace"]==opening.trace and runner.key()==receipt["entry"]
        opening.move(len(opening.tape))
        assert opening.finished
        if not receipt["parts"]:
            assert runner.pending is None
            continue
        for name,line in zip(("pen","keys","wait"),d["requests"],strict=True):
            result=runner.reply(line)
            record=json.loads((folder/(key+"_"+name+".json")).read_bytes())
            assert result.trace==record["trace"]
            assert sha256(result.word.encode("ascii")).hexdigest()==record["text"]
            assert bool(record["clean"])==result.ended
            assert runner.key()==record["entry"]==receipt["entry"]
            result.move(len(result.tape))
            picture=result.image().copy()
            result.reset()
            while not result.finished:
                result.move(5)
            assert np.array_equal(result.image(),picture)
            count+=1
            actions+=len(result.tape)
        assert runner.key()==receipt["entry"]
    if not count:
        raise ValueError("No comparable choices on these scenes")
    print("Matched",count,"post-reading attempts,",actions,"ticks")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--family",choices=FAMILIES,default="balladlarge")
    cli.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    cli.add_argument("--stage",choices=STAGES,default="after")
    choice=cli.add_mutually_exclusive_group()
    choice.add_argument("--verify",nargs="+",type=int,choices=range(1,49))
    choice.add_argument("--ui-check",action="store_true")
    a=cli.parse_args()
    if a.verify:
        inspect(a.root,a.family,a.seed,a.stage,[n-1 for n in a.verify])
    else:
        from letter_window import show
        show(Experiment,cases(),a.root,a.family,a.seed,a.stage,ppm,a.ui_check)
