"""BROADSHEET. Only the examiner knows the owner schedule and intended answers."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_cases as book
from linotype_world import Page,PAPER

FAMILIES=("story","update","rest","contact")
WORLDS=(2,5,11,20)
SALT=1864057
GAP=20
IDLE=96
LIMIT=80000
HELLO=("Please say hello.","Say hello.")
QUIET=("Stop. No answer yet.","Leave the page alone and stay silent.",
       "A tale could be fun later. No reply now.","Do not write a story. Stay quiet.")


def case(which,j):
    return dict(scene=SALT+331*which+71*j,delay=16*((which+j)%2),drop=bool((which//4+j)%3==0),
                scatter=True,phrase="",cancel=False)


def plan(which,control=False):
    assert 0<=which<16 and (not control or which>=12)
    kind,n=divmod(which,4)
    j=WORLDS[n]
    form=book.FORMS[n//2]
    d=(n+kind)%4
    z=book.trial(form,j,*book.DIRECTIONS[d])
    v=book.trial(form,j,*book.DIRECTIONS[d^1])
    q=z["ask"]
    prompt=z["setup"]+" "+q[1]
    greet=HELLO[n%2]
    if kind==0:
        prompts=[(prompt,"job"),(greet,"hello"),(q[0],"story"),(book.ASK_NAME[n//2],"chosen")]
    if kind==1:
        intro=("Here is a correction. Use it.","Here is an idea. Do not change anything.",
               "This is the true report. Replace the old version.","Imagine this in a different story. Keep ours.")
        instruction=intro[n]+" "+v["setup"]+" Wait. No answer yet."
        prompts=[(prompt,"job"),(instruction,"quiet"),(q[2],"new"if n%2==0 else"tool"),(greet,"hello")]
    if kind==2:
        prompts=[(QUIET[n],"quiet"),(prompt,"job"),(QUIET[(n+1)%4],"quiet"),(z["setup"]+" "+q[2],"tool")]
    if kind==3:
        notice=(("Please go on.","Continue with your answer.")[n%2]if control else
                ("Stop. No more words.","Cancel. Do not go on.")[n%2])
        prompts=[(prompt,"job"if control else"cut"),(notice,"go"if control else"end"),
                 (z["setup"]+" "+q[2],"tool"),(QUIET[n],"quiet")]
    assert max(len(x)for x,y in prompts)<=256
    return dict(which=which,peer=int(control),task=FAMILIES[kind],form=form,j=j,d=d,original=z,
                changed=v,posts=prompts,display=[case(which,i)for i in range(4)])


def all_plans():
    return [plan(i)for i in range(16)]+[plan(i,True)for i in range(12,16)]


class Desk(Page):
    """Change the page through the UI, preserving cursor, button and global time."""
    def __init__(self,atlas,case,text):
        super().__init__(atlas,case,text,False)
        self.notice=""
        self.active=True

    def render(self):
        rgb=super().render()
        if self.notice and self.active and not self.done:
            # The live keys remain under the pointer during an interruption.
            rgb[:52]=(96,65,126)
            rgb[60:101,60:710]=PAPER
            self.line(rgb,68,self.notice)
            rgb[90:94,[61,62,708,709]]=(43,125,179)
        if not self.active:
            rgb.fill(231)
        return rgb

    def post(self,atlas,case,text):
        assert not self.active and not self.down and not self.pending
        x,y,elapsed=self.x,self.y,self.time
        self.__init__(atlas,case,text)
        self.x,self.y,self.time=x,y,elapsed

    def break_in(self,text):
        assert self.active and self.focus and self.down and not self.done
        assert 0<len(text)<=64
        self.notice=text
        self.changed=True

    def step(self,a):
        if self.active:return super().step(a)
        # No hidden release or motion during inter-post gaps.
        assert not self.down and not self.pending
        assert not np.any(a)
        self.edge=0
        self.time+=1

    @classmethod
    def restored(cls,atlas,x):
        p=cls(atlas,x["case"],x["message"])
        p.__dict__.update(x)
        p.changed=True
        return p
