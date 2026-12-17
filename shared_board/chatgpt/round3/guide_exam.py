"""R3GUIDE. Run one primary visit. Compare the same responses under gaze controls.

Only the primary continuation advances the graph. Read-only light and
hand interventions run independently from the exact same verbal state.
None of their results are reinjected into a live visit.
"""
from pathlib import Path
import argparse
import sys
import time
import copy
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from guide_cell import Guide,ARMS,LOOKS,COAST,CODE,TAGS,OUT,fingerprint,checksum,numeric,store,message,think
from guide_world import N,SALTS,STYLES,AT,panels,Packet,scene
from guide_fit import install


def teach(net,st,d,j):
    w=d.w
    n=torch.arange(len(st.charge))
    ix=d.late[:,j]
    other=1+10*j-ix
    def push(st,position,film):
        p=Packet(*(x[n,position][:,None] for x in w.events))
        after,edit=net.listen(st,p,film)
        assert not edit.any() and torch.equal(after.conductance,st.conductance)
        return after
    st=push(st,other,w.films[n,other])
    st=push(st,ix,w.films[n^(1<<j),ix])
    return push(st,ix,w.films[n,ix])


def noise(net,st,d):
    for i in range(d.film.size(1)):
        st,edited=net.listen(st,message(d.extras,i),d.film[:,i])
        assert not edited.any()
    return think(st,32)


def say(net,st,w,t):
    before=st.conductance
    st,edit=net.listen(st,message(w.events,t),w.films[:,t])
    changed=(before!=st.conductance).flatten(1).any(1)
    assert (edit==bool(t in (2,7,10))).all()
    st,y=net.respond(st)
    return st,y,changed


def point(net,st,hand,screen,arm):
    frame=screen.missing if arm=="missing" else screen.pixels
    st=net.orient(st,frame,arm)
    path=[]
    strength=[]
    for _ in range(LOOKS):
        st,p,q=net.inspect(st,frame,arm)
        path.append(p)
        strength.append(q)
    coordinates=[]
    movement=[]
    for _ in range(COAST):
        delta=net.move(st,hand)
        hand=(hand+delta).clamp(1.,126.)
        movement.append(delta.norm(dim=-1))
        coordinates.append(hand)
    steps=torch.stack(movement,1)
    result=dict(looks=torch.stack(path,1).int().tolist(),values=torch.stack(strength,1).tolist(),
                peak=st.best.tolist(),end=hand.tolist(),moved=steps.sum(1).tolist(),
                last=steps[:,-5:].sum(1).tolist(),tape=fingerprint((torch.stack(coordinates,1),steps)))
    return st,hand,result


def visit(net,sham,d,k,salt):
    w=d.w
    st=net.start(w.intro)
    initial=fingerprint(numeric(st))
    hands={}
    history=[]
    utterances=[]
    decisions=[]
    for j in range(3):
        if j<2:
            st=teach(net,st,d,j)
        elif k!="short":
            st=noise(net,st,d)
        i=AT[j]
        st,y,c=say(net,st,w,i-1)
        utterances.append(y)
        decisions.append(c)
        st,y,c=say(net,st,w,i)
        utterances.append(y)
        assert not c.any()
        screen=panels(w,salt,j)
        mark=fingerprint(numeric(st))
        arms={}
        for a in ARMS:
            engine=sham if a=="scramble" else net
            after,hands[a],arms[a]=point(engine,st,hands.get(a,screen.hand),screen,a)
            if a=="predict":
                follow=after
        assert fingerprint(numeric(st))==mark
        history.append(dict(screen=screen.proof(),before=mark,arms=arms))
        # No branch but the original can supply any later state.
        st,y,c=say(net,follow,w,i+1)
        utterances.append(y)
        assert not c.any()
    return dict(salt=salt,style=k,world=d.proof(),before=initial,finish=fingerprint(numeric(st)),
                bytes=sum(x[0].numel()*x.element_size() for x in numeric(st)),steps=history,
                changed=torch.stack(decisions,1).int().tolist(),words=torch.stack(utterances,1).tolist())


@torch.inference_mode()
def examine(tag):
    start=int(time.time())
    net=install(Guide(tag),tag,"predict")
    # Independent shuffled-fit control only. Never a second inference path.
    sham=install(copy.deepcopy(net),tag,"scramble")
    proof=checksum(net),checksum(sham)
    rows=[]
    for s in SALTS:
        for k in STYLES:
            d=scene(s,k,N)
            rows.append(visit(net,sham,d,k,s))
            print(tag,s,k,int(time.time())-start,flush=True)
    assert proof==(checksum(net),checksum(sham))
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,models=proof,started=start,ended=int(time.time()),
                                 rows=rows,n=N,coast=COAST,looks=LOOKS))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for tag in p.parse_args().jobs:
        examine(tag)
