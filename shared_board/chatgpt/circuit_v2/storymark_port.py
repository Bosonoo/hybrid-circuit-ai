"""Assemble a single frozen policy and support full simulated state roundtrips."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_STORED
from hashlib import sha256
import json
import sys
import shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageturnr_run as base
from pageturnr_run import (np,torch,os,original,payload,panel,post,room,page,desk,world,
                           actor,checksum,trials,keep,w,r)
import broadsheet_cell as basket
import storymark_actor as live
from storymark_desk import Desk
import storymark_fit as gain
import linocut_run as roller

ARMS=gain.KINDS


def scripts():
    return {**base.scripts(),**gain.files(),**roller.scripts(),
         **{k:w.digest(Path(__file__).with_name(k+".py"))for k in
             ("storymark_actor","storymark_desk","storymark_port")}}


def site(h,i,a):
    assert a in ARMS
    return gain.site(h,i)/a


def assemble(h,i,a):
    room(h)
    entry=gain.site(h,i)
    arm=site(h,i,a)
    arm.mkdir(exist_ok=True)
    head=base.base.place(h,i)
    port=w.read(head/"port.json")
    path=head/"bundle.npz"
    assert port["seed"]==i and port["files"]==base.base.scripts()and w.digest(path)==port["policy"]
    earlier=gain.lexicon(h,i)
    gate,proof=gain.load(h,i,a)
    assert proof["parent"]==port["previous"]==earlier[1]
    with np.load(path,allow_pickle=False)as z:
        assert json.loads(z["lexicon"].tobytes())==list(earlier[0].layout)
    pen=roller.site(h,i)
    ink=w.read(pen/"replay.json")["proof"]
    assert ink["scripts"]==roller.scripts()and ink==w.read(pen/"exam.json")["proof"]
    assert w.digest(pen/"pen.f32")==ink["fit"]["params"]and ink["fit"]["seed"]==i
    parts={"words.json":json.dumps(list(earlier[0].layout),separators=(",",":")).encode(),
           "gate.f32":gain.weights(gate),"paper.f32":(pen/"pen.f32").read_bytes()}
    out=arm/"sealed.zip"
    temp=arm/"temp.zip"
    if not out.exists():
        with ZipFile(temp,"x",compression=ZIP_STORED)as z:
            with z.open(ZipInfo("author.npz"),"w")as target,path.open("rb")as source:
                shutil.copyfileobj(source,target,1048576)
            for k,p in parts.items():z.writestr(ZipInfo(k),p)
        assert not out.exists()
        temp.rename(out)
    rec=dict(seed=i,kind=a,face=port["face"],author=port["policy"],earlier=w.digest(head/"port.json"),
          lesson=w.digest(entry/"repeat.json"),brush=w.digest(pen/"replay.json"),files=scripts(),
          parts={k:sha256(p).hexdigest()for k,p in parts.items()},policy=w.digest(out),bytes=out.stat().st_size)
    net,pair=live.unpack(out,rec)
    assert gain.weights(net.choice)==parts["gate.f32"]
    rec["numbers"]={**live.older.describe(net,pair),"router":gate.n,"pen":ink["fit"]["n"]}
    keep(arm/"assembled.json",rec)
    print("STORYMARK",i,a,rec["policy"],rec["numbers"],flush=True)
    return net,pair,rec


def retrieve(h,i,a):
    root=site(h,i,a)
    rec=w.read(root/"assembled.json")
    assert rec["seed"]==i and rec["kind"]==a and rec["files"]==scripts()
    net,pair=live.unpack(root/"sealed.zip",rec)
    assert live.older.describe(net,pair).items()<=rec["numbers"].items()
    return net,pair,rec


def packed(s,p,log):
    z=payload(s.core,p,log)
    pen=s.pen
    z.update(s_known=s.words.known,s_active=s.words.active,s_decision=s.decision,s_current=s.current,
             s_waves=pen.waves,s_goal=pen.goal,s_frame=np.asarray(pen.frame,"<i4"),
             s_state=np.asarray((s.words.extent,s.mode,s.sheet,pen.prepare,pen.age,pen.failed),"<i8"))
    return z


def restore(z,atlas):
    x={k:v.copy()for k,v in z.items()if k!="edge"and not k.startswith("s_")}
    working,_,log=original.decode(x,atlas)
    p=Desk.rebuild(json.loads(x["control"].tobytes())["scene"],atlas)
    c=basket.Continuous(working,*map(int,z["edge"]))
    n,m,b,t,j,f=map(int,z["s_state"])
    pen=live.picture.Live(tuple(map(int,z["s_frame"])),t,j,f,z["s_waves"].copy(),z["s_goal"].copy())
    v=live.choice.Hearing(z["s_known"].copy(),z["s_active"].copy(),n)
    s=live.State(c,v,pen,m,z["s_decision"].copy(),z["s_current"].copy(),b)
    assert original.stamp(packed(s,p,log))==original.stamp(z)
    return s,p,log


def gap(net,s,p):
    p.active=False
    p.changed=True
    old=s.core
    before=r.fingerprint(old.working.speech)if old.working.speech is not None else ""
    for _ in range(world.GAP):
        act,s,item=live.tick(net,p.frame(),s)
        assert not act.any()and item is None
        p.step(act)
    assert old.elapsed+world.GAP==p.time==s.core.elapsed and not s.core.previous
    assert s.words.extent>=0
    if before:assert before==r.fingerprint(s.core.working.speech)
    return s


def inspect(net,pair,face,atlas):
    task=trials.panels("repeat")[0]
    p=Desk(atlas,*page(atlas,face,task,0))
    s=live.initial(net,pair)
    frame,side=p.frame().copy(),panel(atlas,p)
    assert live.older.marker(frame)
    for age in (1,0):
        rgb=frame.copy()
        if not age:rgb[90:94,60:710]=255
        a,u,v=live.tick(net,rgb,s,age,pane=side)
        assert not a.any()and v is None
    a,t,item=live.tick(net,frame,s,pane=side)
    assert item is not None
    assert actor.equal(item,net.sensor.encode(p.message))
    p.step(a)
    arr=packed(t,p,[])
    other,q,_=restore(arr,atlas)
    assert np.array_equal(q.frame(),p.frame())
    p.wish="no instruction"
    p.message="no question"
    p.button=(600,400)
    p.frame_at=(111,222,88)
    b,u,again=live.tick(net,frame.copy(),s,pane=side.copy())
    assert np.array_equal(a,b)and actor.equal(item,again)
    assert original.stamp(packed(u,q,[]))==original.stamp(arr)
    gap(net,other,q)
    print("invariant",t.mode,original.stamp(arr),flush=True)


if __name__=="__main__":
    h,i,a=Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3]
    assert sys.flags.isolated and not sys.flags.optimize and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert i in (1,2,3)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        n,v,m=assemble(h,i,a)
        inspect(n,v,m["face"],desk.surface.atlas(h)[0])
