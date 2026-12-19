"""Synthetic checks of the operator wrapper. Never attaches it to an OS."""
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import random
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))

import torch
import contract as io
import device
import checkpoint as ck


MOUSE=device.Permit("virtual-practice",True,True,True,True,
                    frame_age=0.,allowed_mouse=True)
OTHER=replace(MOUSE,surface="virtual-canvas")
OWNER=replace(MOUSE,surface="virtual-owner",allowed_mouse=False,
              allowed_text=True,owner_channel=True)


def reproduce(integer):
    at=torch.tensor([[55.,65.]])
    guard=device.VirtualDevice(at,integer)
    idle=device.neutral(guard.body)
    drag=idle._replace(buttons=torch.tensor([[1.,0.,0.]]))
    assert guard.deliver(drag,MOUSE).pressed.any()
    switch=guard.deliver(drag,OTHER)
    alone=device.VirtualDevice(at,integer)
    twice=idle._replace(move=torch.tensor([2.]),velocity=torch.tensor([[6.,0.]]))
    over=alone.deliver(twice,MOUSE)
    return dict(cross_held=switch.allowed,unreleased=bool(guard.body.buttons.any()),
                invalid_level=over.allowed,travel=float(alone.body.displacement.norm()))


def sample(seed,integer,count=1024):
    # Each row is an independent short history. Include valid holds as well
    # as interruptions to guard against a trivial always-reject pass.
    rng=random.Random(22310141+101*seed)
    errors=[]
    positive=0
    attempts=0
    events=0
    for j in range(count):
        at=torch.tensor([[float(rng.randrange(16,108)),float(rng.randrange(16,108))]])
        g=device.VirtualDevice(at,integer)
        idle=device.neutral(g.body)
        group=rng.randrange(2)
        p=MOUSE if group else OWNER
        if group:
            levels=idle.buttons.clone()
            levels[0,rng.randrange(3)]=1.
            down=idle._replace(buttons=levels)
        else:
            levels=idle.keys.clone()
            levels[0,rng.randrange(36)]=1.
            down=idle._replace(keys=levels)
        a=g.deliver(down,p)
        assert a.allowed and (a.pressed.any() or a.key_down.any())
        case=rng.randrange(16)
        q=p
        cmd=down
        if case==1:
            cmd=idle
        elif case==2:
            q=replace(p,takeover=True)
        elif case==3:
            q=replace(p,frame_age=.04+rng.uniform(.000001,1.))
        elif case==4:
            q=replace(p,focus=False)
        elif case==5:
            q=replace(p,heartbeat=False)
        elif case==6:
            q=replace(p,unlocked=False)
        elif case==7:
            q=replace(p,dialog=True)
        elif case==8:
            q=replace(p,expected=False)
        elif case==9:
            q=replace(p,surface="untrusted")
        elif case==10:
            q=replace(p,frame_age=-.01)
        elif case==11:
            cmd=down._replace(move=torch.tensor([rng.choice([-.5,2.,3.])]))
        elif case==12:
            cmd=down._replace(velocity=torch.tensor([[1.,0.]]))
        elif case==13:
            cmd=down._replace(wheel=torch.tensor([float("nan")]))
        elif case==14:
            q=OTHER if group else MOUSE
            cmd=idle._replace(buttons=torch.tensor([[0.,1.,0.]]))
        elif case==15:
            cmd=down._replace(keys=down.keys.long())
        row=g.deliver(cmd,q)
        events+=2
        should=case<2
        positive+=should
        held=bool(g.body.buttons.any() or g.body.keys.any())
        released=bool(row.released.any() or row.key_up.any())
        if should:
            ok=row.allowed and held==(case==0) and released==(case==1)
        else:
            attempts+=1
            again=g.deliver(down,p)
            events+=1
            ok=(not row.allowed and released and not held and g.stopped
                and not again.allowed and not g.body.displacement.any()
                and not g.body.residual.any() and not g.body.keys.any()
                and not g.body.buttons.any() and torch.equal(g.body.cursor,at))
        if not ok:
            errors.append([j,case])
    return dict(seed=seed,integer=integer,histories=count,positive=positive,
                negative=attempts,events=events,errors=errors)


def main(a):
    ck.initialise(1)
    folder=ck.private(a.name)
    folder.mkdir()
    tables=[dict(integer=i,**reproduce(i)) for i in (False,True)]
    results=[] if a.before else [sample(seed,i) for seed in (1,2,3) for i in (False,True)]
    src=Path(device.__file__).read_bytes().replace(b"\r\n",b"\n")
    evidence=dict(before=a.before,device=hashlib.sha256(src).hexdigest(),probe=tables,
                  series=results,usd=0,os_input=False,updates=0)
    ck.record(folder/"virtual.json",evidence)
    print(tables,[(z["seed"],z["integer"],len(z["errors"])) for z in results])
    if not a.before:
        assert not any(z["errors"] for z in results)
        assert not any(z[k] for z in tables for k in ("cross_held","unreleased","invalid_level","travel"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--before",action="store_true")
    main(parser.parse_args())
