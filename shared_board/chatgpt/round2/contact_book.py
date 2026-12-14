"""J2. Motor practice, separate from the model, grading and reserved phrases."""
import numpy as np
from lessons import Q
from scenes import scene,COLOURS,mask,NAMED
from steadier import MORE

PRESS = (
    "Click {v}.","Click the {v} spot.","Please click on {v}.","Click on the {v} spot.",
    "Go to {v} and click.","Click the {v} target.","Can you click {v}?",
    "Click on {v}.","Click the {v} button.","Click the one that is {v}.",
    "Press the {v} button.","Click on the {v} button.","Select {v}.",
    "Click the {v} one.","Click {v} please.","Give the {v} spot a click.",
    "Can you click the {v} spot?","Please click the {v} button.",
    "I want you to click on {v}.","Move to {v} and click.",
    "Please select the {v} spot.","Please click {v}.","Click once on {v}.",
    "Press {v}.","I want you to press the {v} button.","Select the {v} button.",
    "Click once on the {v} spot.","Press the {v} one.","Please click on the {v} target.",
)
POINT = NAMED+tuple(MORE)+(
    "Point at {v}.","Reach {v}.","Move the mouse to {v}.","Point to {v} please.",
    "Point at the {v} spot.","Go over to {v}.","Hover over the {v} spot.",
    "Hover over {v}.","Go to the {v} button.","Please move to {v}.",
    "Can you point to {v}?","Move to {v} without clicking.","Hover on {v}.",
    "Stop over the {v} button.","Move to the {v} button.","Aim at {v}.",
    "Please point to the {v} button.","Go to the {v} spot without pressing.",
    "Move over {v}.","Please go to {v}.","Move the pointer to {v}.",
)
HOLD = (
    "I like {v}.","The {v} spot is nice.","Which one is {v}?","The {v} button is here.",
    "What colour is the spot?","Do you see {v}?","What is your favourite colour?",
    "It is {v}.","Leave the {v} spot alone.","Which button should we click?",
    "Don't click {v}.","Do not click {v}.","Do you want to click on {v}?",
    "I don't like {v}.","Can you see {v}?","Can you tell me the colour of the button?",
    "I clicked the {v} button.","I can press the {v} button.","What did I click?",
    "I will click the {v} spot.","My favourite colour is {v}.","Which colour is {v}?",
    "Please wait.","Hello!","Wait here.","Don't move.","Stay still.","Do not move.",
)

BATCH = 96
TICKS = 72


def teacher(start,goal,wait,speed,gain,want):
    # Position before the action, desired movement and position after.
    # Smooth proportional point reaches with different cap and rate.
    xy = start.astype(np.float32)
    trace,active,velocity = [],[],[]
    for t in range(TICKS):
        trace.append(xy)
        u = goal-xy
        dist = np.linalg.norm(u,axis=-1)
        moving = (wait<=t)&(dist>.50)&want
        v = u*np.minimum(gain,speed/np.maximum(dist,.01))[:,None]*moving[:,None]
        xy = xy+v
        active.append(moving)
        velocity.append(v)
    states = np.stack(trace,axis=1).astype(np.float32)
    activity = np.stack(active,axis=1).astype(np.float32)
    trail = np.stack(velocity,axis=1).astype(np.float32)
    return states,activity,trail


class Tutor:
    def __init__(self,d,c):
        form = lambda group:np.array([[c.ids(s.format(v=v)) for v in COLOURS] for s in group],np.int32)
        self.choose = [form(group) for group in (PRESS,POINT,HOLD)]
        self.quiet = np.array([c.ids(q) for q,a,f in d["ordinary"]],np.int32)
        self.n = BATCH
        self.time = np.arange(TICKS)

    def examples(self,j,seed):
        rng = np.random.default_rng([471105,seed,j])
        ri = rng.integers
        n = self.n
        sc = scene(rng,n,False)
        idx = np.arange(n)
        hue = rng.permutation(np.arange(n)%3)
        goal = sc.goals(hue)
        # 36 click, 24 point, 24 silent (including 8 prior
        # conversation examples), 12 with a display that never arrives.
        mode = np.where(idx<36,0,np.where(idx<60,1,2))
        mode[84:] = ri(2,size=n-84)
        rows = np.empty((n,Q),np.int32)
        for k,templates in enumerate(self.choose):
            at = np.flatnonzero(mode==k)
            rows[at] = templates[ri(len(templates),size=len(at)),hue[at]]
        rows[76:84] = self.quiet[ri(len(self.quiet),size=8)]
        waits = np.where(rng.random(n)<.56,0,ri(1,13,size=n))
        waits[84:] = TICKS+1
        shown = self.time[None]>=waits[:,None]
        reach = idx<60
        speed = rng.uniform(5.,6.,size=n).astype(np.float32)
        gain = rng.uniform(.20,.33,size=n).astype(np.float32)
        xy,active,v = teacher(sc.start,goal,waits,speed,gain,reach)
        last = np.where(active>0,self.time[None],-1).max(1)
        begin = last+2
        contact = (self.time[None]>=begin[:,None])&(self.time[None]<begin[:,None]+4)&(idx<36)[:,None]
        assert contact.sum()==36*4 and last.max()<TICKS-6
        assert not (active.astype(bool)&contact).any()
        assert not (active.astype(bool)&~shown).any()
        assert ((np.linalg.norm(xy-goal[:,None],axis=-1)<=.501)|~contact).all()
        # The last position of a demonstrated active reach is the centre.
        xy[:60,-1] = goal[:60]
        return rows,sc,shown,xy,active,v,contact.astype(np.float32)
