"""Evaluate a privately supplied synthetic interface. No policy or host input."""
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import ModuleType
import argparse
import csv
import json
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

FIXTURE="7aafe3edbf31a8b9e0a80a573583153598a060c13b4957e0bab7a78d0ce40df0"
HERE=Path(__file__).resolve().parent


def reference(path):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=FIXTURE:
        raise ValueError("use the reviewed fixture")
    f=ModuleType("private_keyboard_fixture")
    exec(compile(raw,"private_keyboard_fixture","exec"),f.__dict__)
    return f


def photo(d):
    im=d.frame()
    assert im.mode=="RGB" and im.size==(800,450)
    return sha256(im.tobytes()).digest()


def check_forms(f,seed):
    count=changed=untouched=0
    for mode,ask,a,b,c in product(("type","point"),("giver","receiver","other"),range(2),range(2),range(2)):
        x,y=(f.Desk(seed,reverse=v,receive_form=a,ask=ask,response=mode,shuffle=b,left=c)
             for v in (False,True))
        assert photo(x)!=photo(y)
        for d in (x,y):
            f.scripted_click(d,"next")
        assert photo(x)==photo(y)
        if ask=="other":
            assert x._gold==y._gold
            untouched+=1
        else:
            assert x._gold!=y._gold
            changed+=1
        count+=1
    return dict(pairs=count,changed=changed,untouched=untouched)


def delay(f,seed):
    def open_board(word):
        k=f.Desk(seed,response="copy",shuffle=True,delay=16,copy_text=word)
        for control in ("next","field"):
            f.scripted_click(k,control)
        return k

    def wait_for_echo(a,b):
        equal=[]
        for j in range(17):
            if j:
                for d in (a,b):
                    d.tick(0,0,0)
            equal.append(photo(a)==photo(b))
        assert equal==[True]*16+[False]
        return equal.index(False)

    times=[]
    for repeat in (0,1):
        a,b=open_board("ll"),open_board("ll")
        if repeat:
            for d in (a,b):
                f.scripted_click(d,"l")
                for _ in range(16):
                    d._step(0,0,0)
                assert d.text=="l"
        b.drop=True
        for d in (a,b):
            f.scripted_click(d,"l")
        times.append(wait_for_echo(a,b))
        assert a.text=="l"*(repeat+1) and b.text=="l"*repeat
    # Expose any false safety inference from equality of the final text.
    # The erasing click is next to Send only in some layouts. To keep
    # timing controlled, extend the delay before an extra tap.
    d=open_board("l")
    f.scripted_click(d,"l")
    for _ in range(16):
        d._step(0,0,0)
    d.delay=128
    f.scripted_click(d,"l")
    f.scripted_click(d,"send")
    audit=d.score()
    assert audit["exact"] and audit["outstanding"]==1 and audit["early_send"]==1
    before=d.x
    d.tick(6,0,1)
    assert d.x!=before and not d.down and d.score()["exact"]
    return dict(distinguish=times[0],second_distinguish=times[1],
                exact_with_pending=int(audit["exact"]),early_send=audit["early_send"],
                outstanding=audit["outstanding"],post_move=int(d.x!=before),
                post_press_recorded=int(d.down))


def geometry(f,text,pitch=32):
    # Model writes neither by this rule nor under this driver. Geometry only.
    keys=f.keyboard(pitch=pitch)
    path=[]
    missing=0
    for ch in text:
        if ch.lower() not in keys or ch=="^":
            missing+=1
            continue
        path.extend(f.center(keys[code]) for code in f.strokes(ch))
    ticks=sum(math.ceil(math.dist(a,b)/f.LIMIT) for a,b in zip(path,path[1:]))+2*len(path)
    return dict(chars=len(text),omitted=missing,taps=len(path),ticks=ticks,seconds=round(ticks*.02,2))


def main(path,root):
    f=reference(path)
    rows=[]
    for seed in (1,2,3):
        src=root/"v2workspaceverse"/f"balladlarge{seed}_exam.json"
        reply=json.loads(src.read_bytes())["answers"][-1]
        row=dict(seed=seed,fixture=FIXTURE,evaluation=sha256(src.read_bytes()).hexdigest(),
                 **check_forms(f,seed),**delay(f,seed),words=reply["summary"]["words"],
                 **geometry(f,reply["text"]))
        print(seed,*(f"{k}={v}" for k,v in row.items() if type(v) in (int,float)))
        rows.append(row)
    with (HERE/"metrics/visitkeys.csv").open("w",encoding="utf8",newline="") as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture",type=Path)
    p.add_argument("data",type=Path)
    opt=p.parse_args()
    main(opt.fixture,opt.data)
