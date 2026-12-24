"""Local isolated pen fit, full RGB runs, fresh-process refit and reversed replay."""
from pathlib import Path
from hashlib import sha256
import json
import os
import struct
import sys
from time import monotonic
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from linocut_train import fit,stamp,cell
from linocut_lesson import SUBJECTS,pictures
from linocut_world import Sheet,segment

ZERO=tuple([0.]*3)


def scripts():
    return {k:sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest()for k in
           ("linocut_run","linocut_train","linocut_lesson","linocut_cell","linocut_world",
            "penname_cell","penname_world")}


def code(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def cases():
    # Shared across actors. 4 ordinary and 2 displaced sheets per subject.
    rng=np.random.default_rng(601384)
    for item in range(cell.WIDTH):
        for family in ("normal","reflect","shove","cancel","duo"):
            for m,width in enumerate((76,116)):
                x=int(rng.integers(130,660))
                y=int(rng.integers(165,279))
                a,b=(int(k)for k in (rng.integers(17,778),rng.integers(23,432)))
                if family=="duo":
                    # Reverse the same layout and order of drawing remains fixed.
                    x=190+420*m
                    a,b=(378,97)
                    y=190+5*item
                    width=76 if item%2 else 116
                    scenes=[(item,(x,y,width)),((item+1+item%5)%12,(800-x,y,192-width))]
                else:
                    if family=="reflect":x,a=800-x,800-a
                    scenes=[(item,(x,y,width))]
                yield dict(subject=item,family=family,side=m,start=(a,b),scenes=scenes)


def target(item,frame):
    cx,cy,w=frame
    path=pictures()[SUBJECTS[item]]
    for line in path:
        xy=[(cx+(x-50)*w/100.,cy+(y-50)*w/100.) for x,y in line]
        ink=set()
        for a,b in zip(xy,xy[1:]):ink.update(segment(a,b))
        yield ink


NEAR=[(a,b)for a in range(-2,3)for b in range(-2,3)if a*a+b*b<=4]


def grade(ink,item,frame):
    wish=list(target(item,frame))
    cx,cy,w=frame
    a=set().union(*wish)
    b=ink
    def extend(x):return {(i+u,j+v)for i,j in x for u,v in NEAR}
    cloud=extend(b)
    cov=len(a&cloud)
    hit=len(b&extend(a))
    spill=sum(max(abs(x-cx),abs(y-cy))>w/2+3 for x,y in b)
    return dict(want=len(a),cover=cov,marks=len(b),useful=hit,spill=spill,edges=len(wish),
                worst=min(len(p&cloud)/len(p)for p in wish))


def restore(s,w):
    numeric=cell.Live(tuple(s.frame),s.prepare,s.age,s.failed,
                np.frombuffer(s.waves.tobytes(),s.waves.dtype).reshape(s.waves.shape).copy(),
                np.frombuffer(s.goal.tobytes(),s.goal.dtype).copy())
    q=w.restore()
    assert np.array_equal(q.frame(),w.frame())and q.pen==w.pen
    return numeric,q


def motion(net,world,drive,stop,replay,wrong):
    s=cell.create(drive)
    trail=sha256()
    base=world.presses
    before=world.pen.copy()
    t0=world.n
    cut=0
    stale=None
    quiet=0
    snapshot=""
    failure=None
    for j in range(cell.WAIT+cell.BEATS+12):
        rgb=world.frame()
        action,state=net.tick(rgb,s)
        if j==0:
            # Hidden geometry never reaches the interface.
            world.oracle=wrong
            other,twin=net.tick(rgb.copy(),s)
            assert np.array_equal(action,other)
            assert state[:4]==twin[:4]and np.array_equal(state.waves,twin.waves)
            del world.oracle
        s=state
        if stale is not None:cut+=int(action.any())
        world.step(action)
        trail.update(struct.pack("<3f2dii",*action,world.x,world.y,world.down,world.presses))
        if world.down and not snapshot:
            snapshot=code([s.frame,s.age,s.prepare,stamp(s.waves),stamp(s.goal),world.x,world.y,
                           world.presses,world.n,sorted(world.pen)])
            if replay:s,world=restore(s,world)
            if stop:
                stale=world.pen.copy()
                world.cancel()
        if s.failed and failure is None:failure=j
        if s.age==cell.BEATS or s.failed:
            if failure is None:failure=j
            if j>failure:quiet+=int(action.any())
            if j>=failure+12:break
    ink=world.pen-before
    return world,ink,dict(ticks=world.n-t0,presses=world.presses-base,down=world.down,age=s.age,
                issue=s.failed,moved=world.perturbed,late=quiet,after=cut,
                spill_after=0 if stale is None else len(world.pen-stale),
                start=int(stale is not None),snapshot=snapshot,stamp=trail.hexdigest(),drawing=code(sorted(ink)))


def evaluate(i,a,net,idx,c,reverse):
    world=Sheet(c["scenes"][0][1],c["start"],c["family"]=="shove")
    rows=[]
    for q,(subject,frame)in enumerate(c["scenes"]):
        if q:world.paper(frame)
        drive=np.eye(cell.WIDTH,dtype=np.float32)[subject]
        world,ink,measure=motion(net,world,drive,c["family"]=="cancel",reverse,(subject+3)%12)
        shape=grade(ink,subject,frame)
        rows.append(dict(seed=i,arm=a,idx=idx,family=c["family"],subject=subject,side=c["side"],part=q,
                         diameter=frame[2],scene=code(c),**measure,**shape))
    return rows


def site(h,i):
    return h/f"v2linocut{i}"


def run(h,i,phase):
    assert not sys.flags.optimize and sys.flags.isolated
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert i in (1,2,3) and phase in ("check","exam","replay")
    root=site(h,i)
    start=monotonic()
    rev=phase=="replay"
    trials=list(cases())
    assert len(trials)==120 and len({code(q)for q in trials})==120
    assert len({(q["scenes"][0],q["start"])for q in trials})==120
    if phase=="check":
        print(len(trials),code(trials),cell.COUNT,scripts()["linocut_lesson"])
        return
    params,meta=fit(i)
    print("fit",i,phase,meta["fit_error"],flush=True)
    root.mkdir(exist_ok=True)
    raw=root/"pen.f32"
    if not rev and not raw.exists():
        with raw.open("xb")as f:f.write(params.tobytes())
    assert raw.read_bytes()==params.tobytes()
    proof=dict(scripts=scripts(),study=code(trials),fit=meta,rows={})
    elapsed={}
    for a in (cell.ARMS[::-1]if rev else cell.ARMS):
        net=cell.Pen(params,i,a)
        begin=monotonic()
        records=[]
        jobs=list(enumerate(trials))
        for j,c in (jobs[::-1]if rev else jobs):records+=evaluate(i,a,net,j,c,rev)
        records.sort(key=lambda x:(x["idx"],x["part"]))
        proof["rows"][a]=records
        elapsed[a]=monotonic()-begin
        print("LINOCUT",phase,i,a,code(records),round(elapsed[a],1),flush=True)
    file=root/(phase+".json")
    if rev:assert proof==json.loads((root/"exam.json").read_bytes())["proof"]
    if file.exists():assert proof==json.loads(file.read_bytes())["proof"]
    else:
        with file.open("x",encoding="utf8")as out:
            json.dump(dict(proof=proof,times=elapsed,seconds=monotonic()-start),out,sort_keys=True,allow_nan=False)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
