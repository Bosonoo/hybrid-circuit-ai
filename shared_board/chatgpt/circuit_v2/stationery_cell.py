"""One held answer and a second optical request. No target, world, label or saved text."""
import torch
import numpy as np

from bookplate_cell import THRESHOLD,optical,last_voltage,header
from keyway_cell import align,colour,lattice,locate,symbols,line
from ribbon_cell import observe,return_cap,RETURN
from penname_cell import GATE
from canopy_cell import Reach,perceive


def medium(actor,frame,page):
    """Temporarily charge the shared destination contacts. Protect the unfinished page."""
    base=actor.ready(page)
    if header(frame)!=0:
        return base._replace(closed=3)
    values=line(actor.w,frame,68)
    if values is None or not len(values):
        return base._replace(closed=2)
    x=torch.tensor([[1,*actor.port.encode(values),3]])
    body=actor.net.net
    # No initialisation. Incoming page charges seed this finite visual read.
    # The read does not commit a new answer, edit the book or consume the pending word.
    v,_=last_voltage(body,x,page.language[:-1])
    light=optical(body,actor.net.reader.shape,x,v,"live")
    score=actor.net.goal(light,x>=8,"select").softmax(1)[0]
    k=int(score.argmax()) if float(score.max())>=THRESHOLD else 2
    return base._replace(levels=score,choice=k,closed=int(k==2),first=k,light=score)


def ready(actor,frame,page):
    return Reach(medium(actor,frame,page),None)


def launch(actor,frame,s):
    """Use the observed surface and pointer. Re-read the keyboard after the press."""
    state=s.actor
    pos=locate(frame)
    if state.closed or pos is None or pos[1]:
        return -1,None
    page=state.page
    if state.choice==0 and np.array_equal(frame[4,4],GATE):
        return 0,page
    if state.choice!=1 or header(frame)!=1 or colour(frame)!=0:
        return -1,None
    label=align(actor.w,frame[14:30,30:38,1][None])[0]
    grid,enter,row=lattice(frame),return_cap(frame),observe(actor.w,frame)
    if label!=ord("C")-32 or grid is None or enter is None or row is None or row[0] or len(row[1]):
        return -1,None
    keys=symbols(actor.w,frame,grid)
    if keys is None:
        return -1,None
    hand=page.memory._replace(place=np.vstack((grid,enter)),phase=1,held=0,
                              keys=np.append(keys,np.int16(RETURN)))
    return 1,page._replace(memory=hand)


def route(actor,frame,s):
    """Return raw motor signal as well as contact after the visibility check."""
    if header(frame)!=0:
        mode,page=launch(actor,frame,s)
        zero=np.zeros(3,np.float32)
        return zero,s,zero,"surface",mode,page
    a,t,b,reason,_=perceive(actor,frame,s,"last")
    return a,t,b,reason,-1,None
