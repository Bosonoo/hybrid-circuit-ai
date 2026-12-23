"""CASTING. Exact AIRLOCK examiner and fresh restore from one actor checkpoint."""
from pathlib import Path
import sys
import os
import time
import torch
from shutil import disk_usage
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from casting_build import pack,air,stamp,read,digest,store,host,files,location,FAMILY


def folder(h,a,i):
    return location(h,a,i)/"visits"


def admit(h,a,i):
    for name in FAMILY:
        q=location(h,name,1)
        ref=read(q/"verified.json")
        assert ref["exact"]==1 and ref["files"]==stamp(files())
        assert ref["setup"]==digest(q/"settings.json")
        assert ref["original"]==digest(pack.folder(h,name,1)/"settings.json")
    p=location(h,a,i)
    cfg=read(p/"settings.json")
    path,font=pack.cradle(p)
    v=read(p/"verified.json")
    assert v["files"]==stamp(files())and v["setup"]==digest(p/"settings.json")
    assert v["content"]==cfg["content"]and cfg["files"]==files()
    assert cfg["actor"]==a and cfg["seed"]==i and cfg["torch"]==str(torch.__version__)
    assert digest(font)==cfg["font"]and air.c.lock()==air.LOCK
    return dict(writer=a,seed=i,checkpoint=cfg["checkpoint"],font=cfg["font"],
        parent=digest(p/"verified.json"),constructor=stamp(files()),cases=air.LOCK,
        runner=digest(Path(__file__)),source=cfg["origins"]["writer"])


def guard(home,p):
    pack.restrict(home,p)
    protected=os.path.normcase(os.fspath(p/"teach"))
    def hook(event,args):
        if event!="open" or isinstance(args[0],int):return
        name=os.path.normcase(os.path.realpath(os.fsdecode(args[0])))
        if name.startswith(protected+os.sep):raise PermissionError("practice in a visit")
    sys.addaudithook(hook)
    try:
        (p/"teach"/"settings.json").open("rb").close()
    except PermissionError:return
    raise AssertionError("teacher open")


def judge(home,a,i):
    prior=air.folder(home,a,i)
    base=folder(home,a,i)
    cfg=admit(home,a,i)
    assert read(base/"settings.json")==cfg
    assert read(base/"restart.json")==dict(result=digest(base/"result.json"),
              setup=stamp(cfg),indices=list(reversed(range(16))))
    raw=read(base/"result.json")
    comparisons=[]
    if i==1 or (prior/"restart.json").is_file():
        for j in range(16):
            current=read(air.file(base,j))
            earlier=read(air.file(prior,j))
            assert current["score"]==earlier["score"]
            assert bool(current["verified"])==bool(earlier["verified"])
            if current["verified"]:
                traces=[]
                for root,doc in ((base,current),(prior,earlier)):
                    q=air.witness(root,j)
                    assert digest(q)==doc["snapshot"]
                    x=air.snap.read(q)
                    assert air.snap.stamp(x)==doc["verified"]
                    key,*state=air.snap.unpack(x)
                    assert key==doc["settings"]
                    traces.append(air.snap.stamp(air.snap.pack(tuple(state))))
                assert traces[0]==traces[1]
            comparisons.append(digest(air.file(prior,j)))
    store(base/"checked.json",dict(reference=comparisons,main=digest(base/"restart.json")))
    print(a,i,"graded",len(comparisons),raw["groups"],flush=True)


def run(h,a,i,mode):
    assert mode in ("first","full","replay","judge")
    if mode=="judge":return judge(h,a,i)
    cfg=admit(h,a,i)
    origin=location(h,a,i)
    folder=origin/"visits"
    folder.mkdir(exist_ok=True)
    guard(h,origin)
    path,font=pack.cradle(origin)
    who=host(a).load(path,cfg["checkpoint"],"airlock")
    atlas=np.load(font,allow_pickle=False)
    air.check(who,atlas,i)
    store(folder/"settings.json",cfg)
    full=mode!="first"
    again=mode=="replay"
    indices=tuple(reversed(range(16))) if again else tuple(range(16)) if full else pack.FIRST
    if full:assert read(folder/"first.json")==[digest(air.file(folder,j))for j in pack.FIRST]
    if again:assert read(folder/"result.json")["settings"]==stamp(cfg)
    for j in indices:
        assert disk_usage(h).free>12*2**30
        path=air.file(folder,j)
        if path.exists()and not again:
            assert read(path)["settings"]==stamp(cfg)
            continue
        start=time.monotonic()
        result=air.one(folder,cfg,who,atlas,i,j,again)
        store(path,result)
        z=result["score"]["summary"]
        print(a,i,mode,j,z["ticks"],z["correct"],z["success"],round(time.monotonic()-start,2),flush=True)
    assert air.pc.early.book.checksum(who.hand.desk.net.writer.reader.net)==cfg["source"]
    if not full:
        store(folder/"first.json",[digest(air.file(folder,j))for j in pack.FIRST])
    else:
        visits,summary=air.collect(folder,stamp(cfg))
        assert len(visits)==16
        store(folder/"result.json",summary)
        if again:
            store(folder/"restart.json",dict(result=digest(folder/"result.json"),
                      setup=stamp(cfg),indices=list(indices)))


if __name__=="__main__":
    assert not sys.flags.optimize and sys.flags.isolated
    root=Path(sys.argv[1]).resolve()
    assert root==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert disk_usage(root).free>14*2**30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(root,sys.argv[2],int(sys.argv[3]),sys.argv[4])
