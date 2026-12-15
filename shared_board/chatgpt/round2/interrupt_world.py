"""B1i. Pair a click and a point on the same picture. One correction, five continuations."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from scenes import COLOURS,scene
from lessons import Q,words
from contact_panels import N,LATENCY,RESERVE
from contact_book import PRESS,POINT,HOLD

SALT = 790843
TIMING = {"moving":4,"waiting":45}
KINDS = "OSWEI"
CLICK = ("Click {v}.","Click on {v}.","Click the {v} spot.","Please click {v}.")
REACH = ("Reach {v}.","Point at {v}.","Move to the {v} spot.","Go to {v}.")
FAMILIAR = ("Please wait.","Wait here.","Don't move.","Stay still.")
CANCEL = ("Stop moving now please.","Cancel the request and stay still.",
          "Hold still right where you are.","Never mind. Don't do anything.",
          "Just stop where you are.","Forget it. Stay where you are.",
          "No, wait. Keep the hand still.","Stop. No more movement.")
CHANGE = ("No, I meant {v}.","Actually I meant {v}.","Sorry, it should be {v}.",
          "Make that {v} instead.","No, {v} instead.","I meant the {v} one.",
          "Wait, I meant the {v} spot.","Sorry, {v} please.")


def build(seed):
    rng = np.random.default_rng([SALT,seed])
    a,b = np.array([(a,b) for a in range(3) for b in range(3) if a!=b]*(N//6))[rng.permutation(N)].T
    view = scene(rng,N,True)
    # Rejection sampling keeps the hand distant from the initial goal.
    while True:
        bad = np.linalg.norm(view.start-view.goals(a),axis=1)<=60.
        if not bad.any():
            break
        new = scene(rng,int(bad.sum()),True)
        for x,y in zip(view,new):
            x[bad] = y
    twice = lambda x:np.concatenate([x,x])
    screen = type(view)(*(twice(x) for x in view))
    first,second = twice(a),twice(b)
    def lines(group,indices):
        assert N%len(group)==0
        deck = rng.permutation(np.arange(N)%len(group))
        return [group[k].format(v=COLOURS[i]) for k,i in zip(deck,indices)]
    prompts = {"first":lines(CLICK,a)+lines(REACH,a),"O":[],
               "S":lines(FAMILIAR,b)*2,"W":lines(CANCEL,b)*2,
               "E":lines(CLICK,b)+lines(REACH,b),"I":lines(CHANGE,b)*2}
    for j in "SWI":
        assert prompts[j][:N]==prompts[j][N:]
    for name,idx in (("first",first),("E",second),("I",second)):
        for line,k in zip(prompts[name],idx,strict=True):
            assert COLOURS[k] in words(line)
    assert set(FAMILIAR)<=set(HOLD) and set(CLICK)<=set(PRESS) and set(REACH)<=set(POINT)
    assert all(0<len(words(q))<=Q for rows in prompts.values() for q in rows)
    assert (a!=b).all() and not (view.xy%2).any()
    assert np.array_equal(np.bincount(3*a+b,minlength=9).reshape(3,3),
                          (1-np.eye(3,dtype=int))*(N//6))
    st = hashlib.sha256(json.dumps(prompts,sort_keys=True).encode())
    for x in (*view,a,b):
        st.update(np.ascontiguousarray(x).tobytes())
    return screen,first,second,prompts,st.hexdigest()[:32]


def check():
    from lessons import WORK,load_json
    from direct_practice import forms
    from project import Spoken
    from position_fit import Workshop
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    normal = lambda x:tuple(y.lower() for y in words(x) if y[0].isalpha())
    prior = {normal(q) for q,_,_ in d["ordinary"]}
    base = Workshop(d,c,"cpu")
    prior.update(normal(" ".join(c.pool[i] for i in r if i)) for r in np.unique(base.old,axis=0))
    for word in COLOURS:
        for q in PRESS+POINT+HOLD+forms()[2]+RESERVE[0]+RESERVE[1]:
            prior.add(normal(q.format(v=word,x=word)))
    held = {normal(q.format(v=v)) for q in CANCEL+CHANGE for v in COLOURS}
    assert len(held)==len(CANCEL)+3*len(CHANGE)
    assert not prior&held,prior&held
    print(len(prior),"previous messages checked,",len(held),"reserved stop and correction messages")
    for i in (1,2,3):
        view,a,b,q,h = build(i)
        assert all(np.array_equal(v[:N],v[N:]) for v in (*view,a,b))
        assert (np.linalg.norm(view.start-view.goals(a),axis=1)>60.).all()
        assert h==build(i)[-1]
        print(i,h)


if __name__=="__main__":
    check()
