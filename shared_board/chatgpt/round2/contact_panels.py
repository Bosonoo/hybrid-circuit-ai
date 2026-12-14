"""J2. Independent delayed-display and unexpected-displacement worlds."""
from typing import NamedTuple
import hashlib
import json

import numpy as np
from lessons import words,Q
from scenes import scene,mask,COLOURS
from contact_book import PRESS,POINT,HOLD
from contact_panel import Hidden

N = 192
SALTED = 608452
MAIN = "FWDXB"
PANELS = (*MAIN,"quiet","blank")
LATENCY = 150
RESERVE = (
    ("Click the button that's {v}.","Could you give {v} a click?",
     "Press the spot that is {v}.","Could you press {v} for me?",
     "Go to the {v} button and click it.","Choose the {v} one by clicking it.",
     "Please click the spot coloured {v}.","Use the mouse to click {v}.",
     "Can you select the {v} one?","Click just once on {v}.",
     "I'd like you to click the {v} spot.","Please press the button marked {v}."),
    ("Can you hover over the {v} spot?","Put the pointer on {v}.",
     "Please stop at the {v} target.","Point the cursor at {v}.",
     "Move over the spot that's {v}.","Leave the pointer on the {v} one.",
     "Could you point at the {v} button?","Please hover above {v}.",
     "Put the mouse on the spot that is {v}.","Aim the pointer at {v}.",
     "Can you reach the spot coloured {v}?","Just move over the {v} button."))


class World(NamedTuple):
    lines: list
    screen: tuple
    hue: np.ndarray
    visible: np.ndarray
    shift: np.ndarray
    styles: np.ndarray
    pixels: np.ndarray
    digest: str


def stimuli(rng,kind,hue):
    sc = scene(rng,N,True)
    if kind=="X":
        goal = sc.goals(hue)
        while True:
            bad = np.linalg.norm(sc.start-goal,axis=1)<=60
            if not bad.any():
                break
            sc.start[bad] = rng.uniform(0.,127.,size=(bad.sum(),2))
    if kind=="B":
        while True:
            bad = (sc.xy<10).any((1,2))
            if not bad.any():
                break
            more = scene(rng,int(bad.sum()),True)
            for a,b in zip(sc,more):
                a[bad] = b
    return sc


def world(p,kind,seed,salt=SALTED,reserve=RESERVE):
    rng = np.random.default_rng([salt,seed,sum(map(ord,kind))])
    hue = rng.permutation(np.arange(N)%3)
    sc = stimuli(rng,kind,hue)
    colour = np.array(COLOURS)[hue]
    onset = np.zeros(N,np.int32)
    shift = np.zeros((N,2),np.float32)
    styles = np.zeros((N,3),np.int32)
    image = np.empty((0,128,128,3),np.uint8)
    if kind=="X":
        shift = ((sc.start+64.)%128.).astype(np.float32)
    if kind=="D":
        onset = rng.integers(70,191,size=N,dtype=np.int32)
    if kind=="B":
        styles = rng.integers(4,size=(N,3),dtype=np.int32)
        with Hidden() as board:
            image = np.array([board.set_up(x,i) for x,i in zip(sc.xy,styles)])
    if kind=="blank":
        onset.fill(LATENCY)
    if kind=="quiet":
        options = [x["q"] for x in p["test"] if x["set"] in ("new pairing","new subject")]
        lines = [str(x) for x in rng.choice(options,size=2*N,replace=False)]
    else:
        lines = []
        for t in (reserve if kind=="W" else (PRESS,POINT if kind!="blank" else PRESS)):
            repeat = int(np.ceil(N/len(t)))
            order = rng.permutation(np.tile(np.arange(len(t)),repeat))[:N]
            lines.extend(t[k].format(v=c) for k,c in zip(order,colour))
    assert all(0<len(words(q))<=Q for q in lines)
    assert not (sc.xy%2).any()
    assert len(lines)==2*N and np.array_equal(np.bincount(hue),[N//3]*3)
    if kind in MAIN:
        assert all(colour[i] in words(lines[i]) and colour[i] in words(lines[i+N]) for i in range(N))
    if kind=="X":
        assert (np.linalg.norm(sc.start-sc.goals(hue),axis=-1)>60).all()
    h = hashlib.blake2b(json.dumps(lines).encode(),digest_size=16)
    for array in (*sc,hue,onset,shift,styles,image):
        h.update(array.tobytes())
    twice = lambda x:np.concatenate((x,x))
    return World(lines,type(sc)(*(twice(x) for x in sc)),twice(hue),twice(onset),
                 twice(shift),twice(styles),twice(image),h.hexdigest())


def validate(p):
    from direct_practice import forms
    key = lambda x:tuple(t.lower() for t in words(x.format(v="red",x="red")) if t[0].isalpha())
    old = {key(t) for t in PRESS+POINT+HOLD+forms()[2]}
    held = {key(t) for group in RESERVE for t in group}
    assert len(held)==sum(map(len,RESERVE)) and not old&held,old&held
    for seed in (1,2,3):
        for kind in PANELS:
            row = world(p,kind,seed)
            a = row.screen
            assert all(np.array_equal(v[:N],v[N:]) for v in (*a,row.hue,row.visible,row.pixels))
            if kind=="B":
                with Hidden() as ui:
                    for i,xy in enumerate(a.xy[:N]):
                        assert np.array_equal(ui.set_up(xy,row.styles[i]),row.pixels[i])
                        for k in range(3):
                            ui.press(xy[k])
                            assert ui.release(xy[(k+1)%3]) is None
                            ui.press(xy[k])
                            assert ui.release(xy[k])==k
        print(seed,"matched screens, delays, shifts and local hit testing checked")
    print(len(held),"reserved phrases")
