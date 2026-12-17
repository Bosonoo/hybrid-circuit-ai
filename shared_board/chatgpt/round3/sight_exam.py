"""R3SIGHT. Public traces from the same small screen that opens in Sight Lab."""
import argparse
import time
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sight_core import Sight,CODE,TAGS,OUT,THEMES,room,checksum
from mep_fit import store
from mep_exam import load
from canvas_report import write

COUNT=12
TESTS=[(a,t) for a,t in [("event",False),("blink",False),("blink",True),
                          ("level",False),("both",True)]]


def walk(s,n):
    points=[]
    for _ in range(n):
        s.step()
        points.append([*s.board.pos.tolist(),int(s.moving),int(s.accepted)])
    return points


def visit(s,number,theme,mode,late):
    s.theme,s.number,s.mode,s.late=theme,number,mode,late
    s.reset()
    target=s.board.centre().tolist()
    early=walk(s,11)
    bookmark=s.snapshot()
    mark=s.key()
    move=walk(s,40)
    done=s.key()
    alternate=other=None
    if mode=="both":
        # The teacher places a new marker opposite the original one.
        # Only its pixels reach the model.
        s.restore(bookmark)
        assert mark==s.key()
        s.place(*(127.-s.board.centre()))
        other=s.board.centre().tolist()
        alternate=walk(s,40)
        s.restore(bookmark)
        assert mark==s.key()
        again=walk(s,40)
        assert move==again and s.key()==done
    return dict(number=number,theme=theme,arm=mode,late=late,target=target,before=early,
                normal=move,redirect=alternate,other=other,saved=mark,finish=done)


@torch.inference_mode()
def examine(tag):
    start=int(time.time())
    s=Sight(tag)
    model=checksum(s.model)
    rows=[]
    for theme in THEMES:
        for mode,late in TESTS:
            for i in range(1,COUNT+1):
                rows.append(visit(s,i,theme,mode,late))
            print(tag,theme,mode,late,int(time.time())-start,flush=True)
    assert checksum(s.model)==model
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,model=model,started=start,ended=int(time.time()),
                rows=rows))


def settled(path,target):
    pts=np.asarray(path)
    assert pts.shape==(40,4) and np.isfinite(pts).all()
    return int(np.linalg.norm(pts[-1,:2]-target)<1. and np.all(pts[-5:,2]==0))


def report():
    panels=[]
    for tag in TAGS:
        d=load(OUT/CODE/(tag+"_test.json"))
        assert d["tag"]==tag and d["model"]==load(OUT/"R3STILL"/(tag+"_fit.json"))["model"]
        assert len(d["rows"])==COUNT*len(THEMES)*len(TESTS)
        for k in THEMES:
            for arm,late in TESTS:
                a=[r for r in d["rows"] if (r["arm"],r["theme"],r["late"])==(arm,k,late)]
                assert [p["number"] for p in a]==list(range(1,COUNT+1))
                for r in a:
                    assert np.array_equal(room(r["number"],k).centre(),r["target"])
                    assert len(r["before"])==11
                    if late:
                        assert not np.asarray(r["before"])[:8,2:].any()
                ordinary=sum(settled(r["normal"],r["target"]) for r in a)
                changed=pair=""
                if arm=="both":
                    for r in a:
                        other=np.clip(np.rint(127.-np.array(r["target"])-1.5),1,122)+1.5
                        assert np.array_equal(other,r["other"])
                    changed=sum(settled(r["redirect"],r["other"]) for r in a)
                    pair=sum(settled(r["redirect"],r["other"]) and settled(r["normal"],r["target"]) for r in a)
                passed=int(pair>=10) if arm=="both" and k!="faint" else ""
                panels.append(dict(model=tag[0]+arm,seed=int(tag[-1]),style=k,late=int(late),n=COUNT,
                               initial=ordinary,changed=changed,pair=pair,passed=passed))
        print(tag,"verified")
    write(OUT/CODE/"per_panel.csv",panels)


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS)
    args=p.parse_args()
    if args.jobs:
        for name in args.jobs:
            examine(name)
    else:
        report()
