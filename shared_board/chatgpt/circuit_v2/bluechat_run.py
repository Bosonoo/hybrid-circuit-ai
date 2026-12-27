"""BLUECHAT. Verified terminal instruction course to the new chat stream.

The course seam changes teacher material, not the architecture or optimiser.
This executable is isolated. Restore all module bindings even if a test fails.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bluelift_run as lift
from bluelift_run import w,p,q,torch,qualified

FILES=("bluechat_run","bluelift_run","blueleaf_quick","quickclass","blueleaf_train")
SPLIT="chat"


def place(home,i):
    assert i in (1,2,3)
    return home/f"v2bluechat{i}"


def how_far(window,covered,targets,summary,terminal,fail):
    end=summary["windows"]
    assert 0<window<=end and 0<=covered<=summary["visits"]
    assert 0<targets<=summary["labels"]
    if terminal:
        assert (window,covered,targets)==(end,summary["visits"],summary["labels"])
    else:
        assert fail==3 and window<end and covered<summary["visits"]
    return dict(windows=end,visits=summary["visits"],labels=summary["labels"],
                window=window,used=covered,targets=targets,partial=int(not terminal))


def source(home,i):
    origin=p.here(home,i,lift.ARM)
    if (origin/"done.json").exists():
        d,n,key=p.previous(home,i)
        assert origin==d and not(lift.place(home,i)/"start.json").exists()
        meta=w.read(d/"start.json")["meta"]
        last,_,fail,checks=p.timeline(d,meta)
        assert n==last["window"] and w.read(d/"done.json")["history"]==checks
        tag="original"
    else:
        d=lift.place(home,i)
        old,root,r,base,meta=lift.anchor(home,i)
        last,_,fail,checks=lift.chain(d,meta)
        n,key=last["window"],last["record"]
        endpoint=meta["revision"]["control"]["step"]
        assert last["step"]>=endpoint and len(checks)>=3
        assert checks[2][0]==endpoint
        for j,*_ in checks[:3]:
            _,block=lift.find(d,j)
            lift.compare(old,j,block["history"],block["covered"])
        if (d/"done.json").exists():
            z=w.read(d/"done.json")
            assert z["last"]==last and z["history"]==checks
        tag=meta["revision"]["choice"]
    assert meta["file"]==lift.ARM and meta["seed"]==i
    a=w.read(d/"pre.json")
    assert a==w.read(d/"replayed.json") and a["config"]==w.stamp(meta)
    assert last["record"]==w.digest(d/f"record{n}.json")
    u=w.read(d/f"record{n}.json")
    assert u["config"]==w.stamp(meta) and u["eval"] and u["step"]==last["step"]
    assert u["file"]==w.digest(d/f"carry{n}.pt")
    coverage=how_far(n,u["covered"],u["targets"],meta["backing"]["plan"]["summary"],
                     (d/"done.json").is_file(),fail)
    handover=dict(**coverage,seed=i,step=u["step"],failures=fail,course=tag,key=key,
                  config=u["config"],record=last["record"],file=u["file"],writer=u["writer"],
                  proof=u["proof"],replay=w.digest(d/"replayed.json"))
    return (d,n,key),handover


def programs():
    return {k:w.digest(Path(__file__).with_name(k+".py"))for k in FILES}


def validate(home,i,d,meta):
    earlier,link=source(home,i)
    assert meta["bridge"]==link and meta["previous"]==earlier[2]
    assert meta["wrapper"]==programs()
    assert meta["seed"]==i and meta["file"]==SPLIT and meta["code"]==w.stamp(w.code())
    assert w.read(d/"start.json")["writer"]==link["writer"]
    assert meta["programs"]==w.read(earlier[0]/"start.json")["meta"]["programs"]
    assert all(w.digest(Path(__file__).with_name(k+".py"))==value for k,value in meta["programs"].items())
    return link


def run(private,home,i,phase,blocks):
    assert phase in ("pre","block") and 1<=blocks<=60
    qualified(home)
    earlier,link=source(home,i)
    root=place(home,i)
    root.mkdir(exist_ok=True)
    assert not (p.here(home,i,SPLIT)/"start.json").exists()
    before=p.here,p.previous,p.specification,p.guard
    def here(h,j,split):
        if split!=SPLIT:return before[0](h,j,split)
        assert (h,j)==(home,i)
        return root
    def previous(h,j):
        assert (h,j)==(home,i)
        return earlier
    def spec(h,j,split,fixed,backing):
        doc=before[2](h,j,split,fixed,backing)
        assert doc["previous"]==link["key"]and doc["rate"]==.00005 and doc["mix"]==.75
        return dict(doc,bridge=link,wrapper=programs())
    try:
        p.here,p.previous,p.specification=here,previous,spec
        p.guard=lift.Cooling().sample
        if phase=="pre":
            p.run(private,home,i,SPLIT,phase,1)
        else:
            lift.Job(home,i,SPLIT).run(private,home,blocks)
    finally:
        p.here,p.previous,p.specification,p.guard=before
    meta=w.read(root/"start.json")["meta"]
    assert validate(home,i,root,meta)==link
    last,_,failed,checks=p.timeline(root,meta)
    print("BLUECHAT",i,link["course"],link["partial"],last["step"],last["window"],failed,checks[-3:])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)in (5,6)
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]) if len(sys.argv)==6 else 1)
