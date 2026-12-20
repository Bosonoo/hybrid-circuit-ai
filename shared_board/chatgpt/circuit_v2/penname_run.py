"""Assess the separate print readout on unfamiliar sequences and perturbations."""
from argparse import ArgumentParser
from hashlib import sha256
import copy
import json
from pathlib import Path
import pickle
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from penname_cell import State,LIMIT,BASE,WAIT,STEPS
from penname_cases import rows,TESTS,paths,lock
from penname_fit import save,receipt,source,LOCK,load
from penname_world import Paper,segment
from penname_drive import Outlet

NEAR=[(dx,dy) for dx in range(-2,3) for dy in range(-2,3) if dx*dx+dy*dy<=4]


def ideal(ch,x,y,pitch):
    pixels=set()
    for line in paths(ch):
        scaled=line*pitch/BASE+[x,y]
        for a,b in zip(scaled,scaled[1:]):
            pixels.update(segment(a,b))
    return pixels


def cover(a,b):
    if not a:
        return float(not b)
    full={(x+dx,y+dy) for x,y in b for dx,dy in NEAR}
    return len(a & full)/len(a)


def score(ink,wish,data):
    left,top,pitch=(data[k] for k in ("left","top","pitch"))
    width=len(wish)*pitch
    above=top-2
    below=top+pitch+2
    spill=sum(not (left<=x<left+width and above<=y<=below) for x,y in ink)
    scores=[]
    for i,ch in enumerate(wish):
        x0=left+i*pitch
        aim=ideal(ch,x0,top,pitch)
        found={(x,y) for x,y in ink if x0<=x<x0+pitch}
        scores.append((cover(aim,found),cover(found,aim)))
    c,p=(min(s) for s in zip(*scores)) if scores else (0.,0.)
    return dict(ink=len(ink),coverage=c,precision=p,spill=spill,
        letters=len(scores),correct=sum(min(v)>=.90 for v in scores),
        shape=int(c>=.90 and p>=.90 and not spill))


def integrity(board,control,c,s):
    # The actor sees only an RGB view, one contact and its current state.
    frame=board.frame()
    a,t=control.tick(frame,s,c)
    twin=copy.deepcopy(board)
    twin.expected="unavailable"
    assert np.array_equal(twin.frame(),frame)
    b,u=control.tick(twin.frame(),s,c)
    assert t==u and np.array_equal(a,b)
    return a,t


def tape(control,d,pitch):
    spec=dict(left=d["left"],top=d["top"],pitch=pitch)
    scene=Paper(spec,d["start"])
    seq=[ord(c)-32 for c in d["word"]]
    s=State()
    traces=[]
    duplicate=0
    cancel=0
    twin=None
    while scene.n<WAIT+len(seq)*STEPS:
        if scene.n>=WAIT and s.beat<0:
            break
        if s.failed or s.slot==len(seq):
            break
        c=seq[s.slot]
        if s.beat==STEPS//2 and not s.slot:
            # Locally generated, in-memory roundtrip only.
            twin,shadow=pickle.loads(pickle.dumps((scene,s),protocol=5))
        if not traces:
            a,s=integrity(scene,control,c,s)
        else:
            a,s=control.tick(scene.frame(),s,c)
        scene.step(a)
        traces.append(a)
        if twin is not None:
            b,shadow=control.tick(twin.frame(),shadow,c)
            assert np.array_equal(a,b) and shadow==s
            twin.step(b)
            assert (scene.x,scene.y,scene.pen,scene.down)==(twin.x,twin.y,twin.pen,twin.down)
            duplicate+=1
            if duplicate==10:
                twin=None
        if scene.down and not cancel:
            alt=copy.deepcopy(scene)
            alt.cancel()
            ink=alt.pen.copy()
            p=s
            for _ in range(10):
                b,p=control.tick(alt.frame(),p,c)
                alt.step(b)
                assert not b.any() and not alt.down and alt.pen==ink
            cancel=1
    # Loss of the pending contact is the end state. Check actual discharge.
    complete=int(not s.failed and s.slot==len(seq) and not scene.down)
    if complete:
        for _ in range(10):
            a,s=control.tick(scene.frame(),s,None)
            scene.step(a)
            assert not a.any() and not scene.down
            traces.append(a)
    empty=Paper(spec,d["start"])
    empty.cancel()
    q=State()
    for _ in range(10):
        b,q=control.tick(empty.frame(),q,seq[0])
        empty.step(b)
        assert not b.any() and not empty.pen
    actions=np.asarray(traces,np.float32)
    ink=score(scene.pen,d["word"],spec)
    return actions,dict(group=d["group"],pitch=pitch,n=len(actions),restart=duplicate,
        attempts=scene.presses,held=int(scene.down),empty=1,cancel=cancel,finished=complete,
        fault=s.failed,approach=s.approach,trace=sha256(actions.tobytes()).hexdigest(),
        **ink,passed=int(complete and duplicate==10 and cancel and ink["shape"]))


def config(seed,proof):
    return dict(seed=seed,seal=LOCK,arm=proof["sha"],code=source("penname_cases","penname_cell",
            "penname_fit","penname_world","penname_drive","penname_run"))


def trial(root,seed):
    assert lock()==LOCK
    weights,proof=load(root,seed)
    folder=root/("v2pennametrial"+str(seed))
    folder.mkdir(exist_ok=True)
    cfg=config(seed,proof)
    save(folder/"settings.json",cfg)
    for kind in TESTS:
        control=Outlet(weights,seed,kind)
        for change in (0,1):
            tag=kind+str(change)
            result=folder/(tag+".json")
            file=folder/(tag+".npy")
            if result.exists():
                record=json.loads(result.read_bytes())
                assert record["config"]==cfg and record["trace"]==receipt(file)
                continue
            t=time.monotonic()
            cases=[]
            motion=[]
            for d in rows(seed):
                x,r=tape(control,d,d["other"] if change else BASE)
                motion.append(x)
                cases.append(r)
            joined=np.concatenate(motion)
            if not file.is_file():
                with file.open("xb") as f:
                    np.save(f,joined,allow_pickle=False)
            assert np.array_equal(np.load(file,allow_pickle=False),joined)
            save(result,dict(config=cfg,kind=kind,changed=change,cases=cases,
                seconds=time.monotonic()-t,trace=receipt(file)))
            print(seed,tag,len(cases),len(joined),round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    trial(a.root,a.seed)
