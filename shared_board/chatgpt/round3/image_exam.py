"""R3ZOOMR. Test the same frozen plan at different visual scales."""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from image_world import case,N,SALTS,STYLES,AT,panels
from image_cell import ARMS,TAGS,CODE,observer,LOOKS,COAST,OUT,fingerprint,checksum,numeric,store
from guide_exam import teach,noise,say


def point(net,st,hand,screen,arm):
    frame=screen.missing if arm in ("missing","allow") else screen.pixels
    st=net.orient(st,frame,arm)
    start=[]
    path=[]
    strength=[]
    matched=[]
    zoom=[]
    initial=[]
    # Last field indexes the chosen filter and size. The earlier
    # inverse control retains its original numerical fit here.
    fidelity=[]
    for _ in range(LOOKS):
        st,p,q,c,verified,m,coarse,res=net.inspect(st,frame,arm)
        zoom.append(m)
        initial.append(coarse)
        fidelity.append(res)
        start.append(c)
        path.append(p)
        strength.append(q)
        matched.append(verified.int())
    positions=[]
    movement=[]
    for _ in range(COAST):
        delta=net.move(st,hand,arm)
        hand=(hand+delta).clamp(1.,126.)
        movement.append(delta.norm(dim=-1))
        positions.append(hand)
    steps=torch.stack(movement,1)
    result=dict(looks=torch.stack(path,1).int().tolist(),values=torch.stack(strength,1).tolist(),
                starts=torch.stack(start,1).int().tolist(),match=torch.stack(matched,1).tolist(),
                sides=torch.stack(zoom,1).tolist(),guesses=torch.stack(initial,1).tolist(),
                fit=torch.stack(fidelity,1).tolist(),permit=net.enable(st,arm).int().tolist(),aim=st.aim.int().tolist(),
                peak=st.best[:,0].tolist(),end=hand.tolist(),moved=steps.sum(1).tolist(),
                last=steps[:,-5:].sum(1).tolist(),tape=fingerprint((torch.stack(positions,1),steps)))
    return st,hand,result


def visit(net,d,k,salt):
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
        screen=panels(w,salt,j,k)
        mark=fingerprint(numeric(st))
        arms={}
        for a in ARMS:
            after,hands[a],arms[a]=point(net,st,hands.get(a,screen.hand),screen,a)
            if a=="forward":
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
    net=observer(tag)
    orig=checksum(net)
    rows=[]
    for s in SALTS:
        for k in STYLES:
            d=case(s,k,N)
            rows.append(visit(net,d,k,s))
            print(tag,s,k,int(time.time())-start,flush=True)
    assert orig==checksum(net)
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,model=orig,started=start,ended=int(time.time()),
                                 rows=rows,n=N,coast=COAST,looks=LOOKS))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for tag in p.parse_args().jobs:
        examine(tag)
