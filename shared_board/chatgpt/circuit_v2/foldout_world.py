"""FOLDOUT companion to the simulated SAMEWINDOW menu. No live window."""
from doorway_world import Menu
from keyway_world import PAPER,Screen
import numpy as np
import incharacter_cases as cases


def stream():
    for form in cases.FORMS:
        for d,pair in enumerate(cases.DIRECTIONS):
            for k in range(4):
                for j in range(24):
                    x=cases.trial(form,j,*pair)
                    yield form,j,k,d,x["setup"]+" "+x["ask"][k]
    import incharacter_lesson as lesson
    for k in range(4):
        for j,d in enumerate(lesson.controls()):
            yield "retained",j,k,0,d[k][0]
    for j,q in enumerate((*cases.ASK_NAME,cases.DISTRACT)):
        yield "later",j,0,0,q


def desk(bank,face,scene):
    return Menu(bank,dict(scene=scene,delay=0,face=face,phrase="",scatter=True),"")


def reference(panel,order):
    assert sorted(order)==list(range(95))
    a=np.full((450,800,3),PAPER,dtype=np.uint8)
    s="".join(chr(32+k)for k in order)
    Screen.line(panel,a,310,s[:64])
    Screen.line(panel,a,334,s[64:])
    return a


def frame(panel,text,wide=True):
    assert 1<=len(text)<=256 and min(map(ord,text))>=32 and max(map(ord,text))<=126
    panel.message="" if wide else text
    frame=panel.render()
    if wide:
        # The menu stays in place between the first and remaining lines.
        frame[60:101,60:710]=PAPER
        frame[218:299,60:710]=PAPER
        for j,y in enumerate((68,224,248,272)):
            Screen.line(panel,frame,y,text[64*j:64*j+64])
    frame[90:94,[61,62,708,709]]=(43,125,179)
    return frame
