"""STORYMARKR. Reuse the same desk, sensor, transition, forks and scoring."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
from zipfile import ZipFile,ZipInfo,ZIP_STORED
import json
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storymark_run import (w,live,torch,os,np,trials,desk,cases,room,ARMS,ACQUIRE,INK,SETTLE,LIMIT,
                  PHASES,STOPS,ORDER,data,donors,prefix,scripts as older)
from storymark_io import branch,codec
from storymark_port import base,roller,keep,inspect
import storymarkr_fit as gain


def scripts():
    return {**older(),**gain.files(),"storymark_io":codec(),"storymarkr_run":w.digest(Path(__file__))}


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
    print("STORYMARKR",i,a,rec["policy"],rec["numbers"],flush=True)
    return net,pair,rec


def retrieve(h,i,a):
    root=site(h,i,a)
    rec=w.read(root/"assembled.json")
    assert rec["seed"]==i and rec["kind"]==a and rec["files"]==scripts()
    net,pair=live.unpack(root/"sealed.zip",rec)
    assert live.older.describe(net,pair).items()<=rec["numbers"].items()
    return net,pair,rec


def run(h,i,a,stage):
    assert sys.flags.isolated and not sys.flags.optimize and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert i in (1,2,3)and a in ARMS and stage in PHASES
    start=monotonic()
    room(h)
    root=site(h,i,a)
    if stage=="write":
        net,pair,rec=assemble(h,i,a)
        inspect(net,pair,rec["face"],desk.surface.atlas(h)[0])
    else:net,pair,rec=retrieve(h,i,a)
    atlas,finger=desk.surface.atlas(h)
    first=stage in PHASES[:2]
    rev=stage in ("rewrite","reread")
    face=rec["face"]
    plan=[trials.panels(g)[j]for g,j in ORDER]
    proof=dict(seed=i,gate=a,files=scripts(),receipt=w.digest(root/"assembled.json"),policy=rec["policy"],
               desk=w.stamp(plan),forms=w.stamp([cases.prompts(*k)for k in ORDER]),atlas=finger,
               limits=[LIMIT,ACQUIRE,INK,SETTLE],orders=list(STOPS),face=face,records={})
    if not first:
        initial=w.read(root/"write.json")["proof"]
        assert initial==w.read(root/"rewrite.json")["proof"]and initial["files"]==scripts()
        proof["prefix"]=w.stamp(initial)
        book=[data(root,k,atlas)for k in range(8)]
        for k in range(8):assert initial["records"][str(k)]==w.digest(root/("story%02d.json"%k))
        donor=donors(book)
    cost={}
    ticks=0
    for k in reversed(range(8))if rev else range(8):
        room(h)
        now=monotonic()
        if first:seal,n=prefix(net,pair,atlas,face,plan[k],k,root,i,rev)
        else:seal,n=branch(net,atlas,face,plan[k],k,root,i,rev,book,donor[k])
        proof["records"][str(k)]=seal
        ticks+=n
        cost[str(k)]=monotonic()-now
        print("STORYMARKR",i,a,stage,k,n,round(cost[str(k)],1),flush=True)
    p=root/(stage+".json")
    if rev:assert proof==w.read(root/("write.json"if first else "read.json"))["proof"]
    if p.exists():assert w.read(p)["proof"]==proof
    else:w.write(p,dict(proof=proof,ticks=ticks,cost=cost,seconds=monotonic()-start))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
