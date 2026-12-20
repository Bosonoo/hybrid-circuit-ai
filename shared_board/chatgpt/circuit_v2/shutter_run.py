"""Compare a persistent menu band to the saved instantaneous choices."""
import sys
from pathlib import Path
import argparse,json,time
from hashlib import sha256
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from doorway_run import (launch,scene_subset,settings as old,rating,scene,Menu,restore,
                         replay,prove,FAMILIES,KINDS,PANEL,store,signature,digest)
from shutter_cell import Shutter,doors,locate,MAP_BYTES


def settings(a,i,k,identity):
    source={m:digest(Path(__file__).with_name(m+".py")) for m in ("shutter_run","shutter_cell")}
    return dict(family=a,seed=i,kind=k,base=old(a,i,k,identity),source=source,bytes=MAP_BYTES)


def observed(w,rgb,choice):
    if not 0<=choice<=1:
        return "no_aim"
    info=doors(w,rgb)
    if info is None:
        return "marker"
    shape,labels=info
    desired=(ord("W")-32,ord("C")-32)[choice]
    return "visible" if (labels==desired).sum()==1 else "letter"


def shadow(actor,bank,d,view,r,commands):
    """No output from this offline diagnosis is given back to the actor."""
    assert sha256(commands.tobytes()).hexdigest()==r["actions"]
    if r["closed"]!=4:
        return "other",0
    q=Menu(bank,scene(d["group"]),d["prompt"],view)
    assert sha256(q.frame().tobytes()).hexdigest()==r["image"]
    for v in commands[:-1]:
        q.step(v)
    frame=q.frame()
    failed="pointer" if locate(frame) is None else observed(actor.w,frame,r["choice"])
    assert failed!="visible"
    clean=observed(actor.w,q.render(),r["choice"])
    return failed,int(clean=="visible")


def checkpoint(actor,bank,d,view,commands):
    world=Menu(bank,scene(d["group"]),d["prompt"],view)
    s=actor.ready(None)
    for i in range(5):
        cmd,s=actor.move(world.frame(),s)
        assert np.array_equal(commands[i],cmd)
        world.step(cmd)
    assert s.field.nbytes==MAP_BYTES
    other,q=replay((s,world))
    assert not np.shares_memory(s.field,other.field)
    for i in range(5,15):
        one=actor.move(world.frame(),s)
        two=actor.move(q.frame(),other)
        prove(one,two)
        cmd,s=one
        _,other=two
        assert np.array_equal(commands[i],cmd) and np.array_equal(s.field,other.field)
        world.step(cmd)
        q.step(two[0])
    assert np.array_equal(q.frame(),world.frame())
    return 10


def panel(dest,source,cfg,actor,bank,view):
    p=dest/(view+".json")
    if p.is_file():
        assert json.loads(p.read_bytes())["setup"]==signature(cfg)
        return
    t=time.monotonic()
    deck=scene_subset(view)
    a=source/(view+".json")
    b=source/(view+".npy")
    doc=json.loads(a.read_bytes())
    assert doc["setup"]==signature(cfg["base"]) and doc["actions"]==digest(b)
    old_tape=np.load(b,allow_pickle=False)
    out=[]
    moves=[]
    start=0
    for j,(d,r) in enumerate(zip(deck,doc["rows"],strict=True)):
        world=Menu(bank,scene(d["group"]),d["prompt"],view)
        check=j%24==0
        _,tape,s=launch(actor,None,world,d["prompt"],check)
        ticks=checkpoint(actor,bank,d,view,tape) if check and len(tape)>=15 else 0
        assert all(s[k]==r[k] for k in ("image","choice","argmax","write","reply","rest","seen"))
        end=start+r["ticks"]
        lost,fixed=shadow(actor,bank,d,view,r,old_tape[start:end])
        start=end
        out.append(dict(group=d["group"],intent=d["intent"],**s,**rating(d,view,s),
                         old_loss=lost,clean_visible=fixed,map_replay=ticks))
        moves.append(tape)
    assert start==len(old_tape)
    path=dest/(view+".npy")
    all_moves=np.concatenate(moves)
    if path.is_file():
        assert np.array_equal(np.load(path,allow_pickle=False),all_moves)
    else:
        with path.open("xb") as f:
            np.save(f,all_moves,allow_pickle=False)
    store(p,dict(setup=signature(cfg),view=view,previous=digest(a),rows=out,actions=digest(path),
                 seconds=time.monotonic()-t))
    print(cfg["family"],cfg["seed"],cfg["kind"],view,len(out),round(time.monotonic()-t,2),flush=True)


@torch.inference_mode()
def run(root,a,i,k):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen,bank,identity=restore(root,a,i,k)
    controller=Shutter(frozen)
    cfg=settings(a,i,k,identity)
    src=root/("v2doorway"+k+a+str(i))
    assert cfg["base"]==json.loads((src/"settings.json").read_bytes())
    dest=root/("v2shutter"+k+a+str(i))
    dest.mkdir(exist_ok=True)
    p=dest/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==cfg
    else:
        store(p,cfg)
    for view in PANEL:
        panel(dest,src,cfg,controller,bank,view)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("kind",choices=KINDS)
    z=p.parse_args()
    run(z.root,z.family,z.seed,z.kind)
