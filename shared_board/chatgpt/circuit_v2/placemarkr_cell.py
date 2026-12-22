"""PLACEMARKR. Suppress low agreements before applying the same contact."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placemark_cell as previous
from placemark_cell import COST,SEED,SIZE,RIDGE,TARGETS,topic,history,compare
ROUTES=(*previous.ROUTES,"add")
LOW=.75


def signal(s):
    return np.clip((s-LOW)/(1.-LOW),0.,1.)


def learn(q,s,tasks,utility,i):
    v=signal(s)
    w=previous.learn(q,v,tasks,utility,i)
    w["add"]=previous.ridge(np.concatenate((q,v),1),utility-COST)
    return w


def control(w,q,s,peer,early):
    v=signal(s)
    z=previous.control(w,q,v,signal(peer),early)
    z["fixed"]=.5-s[:,0]
    z["add"]=np.tanh(np.concatenate((q,v),1) @ w["add"][:-1]+w["add"][-1])
    assert tuple(z)==ROUTES
    return z
