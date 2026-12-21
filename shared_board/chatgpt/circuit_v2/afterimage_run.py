"""AFTERIMAGE. Isolate cursor occlusion on a calibrated menu. No file or OS access by the actor."""
from pathlib import Path
from hashlib import sha256
import argparse
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from afterimage_cell import (Retina,Frame,State,aim,locate,advance,covered,MAXAGE,SIDE,CURRENTS,
                           unlit)
from notepad_cases import layout,sig
from notepad_course import assemble_model,verified
from notepad_desk import (Reading,MOTION,QUIET,trace,scene,replay_scene,equal,replay)
from notepad_run import files,store,save,read,digest,directory
from bookplate_run import fingerprint

PARENTS=("barebriefbase","bareequalres")
MODES=("plain","hold")
SALT=8317973
CHOICE=(0,1,3)
QUIET_N=24
ACTIVE=72
PROBES=24


def folder(root,arm,i):
    return root/("v2afterimage"+arm+str(i))


def planned():
    for j in range(ACTIVE+PROBES+QUIET_N):
        mode=("natural" if j<36 else "shift" if j<72 else
              "double" if j<84 else "withdraw" if j<96 else "quiet")
        use=2 if mode=="quiet" else CHOICE[j%3]
        base=layout(SALT,j*2,j%5)
        yield dict(index=j,layout=base,kind=mode,expected=use)


def config(arm,i):
    tests=list(planned())
    assert len({x["layout"]["scene"] for x in tests})==len(tests)
    return dict(arm=arm,seed=i,limit=MOTION,wait=QUIET,length=SIDE,age=MAXAGE,
                currents=CURRENTS,stimuli=sig(tests),salt=SALT,
                code={k:digest(Path(__file__).with_name(k+".py")) for k in
                     ("afterimage_run","afterimage_cell","notepad_cell","notepad_cases",
                      "notepad_desk","bookplate_cell","bookplate_world","keyway_cell",
                      "doorway_cell","doorway_world")})


def start(actor,case):
    entry=actor.ready()
    which=case["expected"]
    levels=torch.zeros(4)
    levels[which]=1.
    # Only in this examiner's local movement screen. No production
    # answer, letter, caption recognition, key or coordinate is supplied.
    return entry._replace(choice=which,first=which,levels=levels,light=levels,
                          closed=int(which==2))


def movie(bank,case):
    mode=case["kind"]
    return Reading(bank,case["layout"],"Select one.","",view="natural" if mode=="quiet" else mode)


def equal_frame(one,two):
    # The isolated instruction has no lexical state yet. The ordinary
    # bookplate comparator takes a max over a nonempty language state.
    u,r=one
    v,s=two
    assert np.array_equal(u,v) and fingerprint(r.page)==fingerprint(s.page)
    assert torch.equal(r.levels,s.levels) and torch.equal(r.light,s.light)
    assert (r.choice,r.closed,r.viewed,r.first)==(s.choice,s.closed,s.viewed,s.first)
    if r.page.language:
        equal(one,two)


def parity(one,two):
    equal_frame(one,two)
    assert all(np.array_equal(x,y) for x,y in zip(one[1].surface,two[1].surface,strict=True))


def fresh(frame,model,choice):
    return aim(model.w,frame,choice) is not None and locate(frame) is not None


def plain_equal(model,before,frame,result):
    equal_frame(model.desk.move(frame,State(*before[:-1])),result)


def visit(actor,bank,case):
    # Examiner compares hidden and displayed views on failure. It does not
    # send a cleaned image, camera aim, target or requested action to move.
    world=movie(bank,case)
    x=start(actor,case)
    k=case["expected"]
    cmds=[]
    losses=explained=recovered=denied=live=proposed=0
    split=-1
    why="clear"
    first=sha256(world.frame().tobytes()).hexdigest()
    for j in range(MOTION):
        frame=world.frame()
        answer=actor.move(frame,x)
        if not actor.enabled:
            plain_equal(actor,x,frame,answer)
        move,nxt=answer
        missing=k!=2 and not x.closed and not fresh(frame,actor,k)
        if missing:
            losses+=1
            if locate(frame) is not None and aim(actor.w,world.render(),k) is not None:
                explained+=1
            if not nxt.closed:
                recovered+=1
                if split<0:
                    split=j
                    # Resume from immediately before the recovered tick.
                    other,copy=replay((x,world))
                    parity(answer,actor.move(copy.frame(),other))
            denied+=int(nxt.closed==7)
        if split>=0:
            check=actor.move(copy.frame(),other)
            parity(answer,check)
            copy.step(check[0])
            other=check[1]
            live+=1
        if move[2]>=.65 and not world.down:
            proposed+=1
            assert not missing
        cmds.append(move)
        world.step(move)
        x=nxt
        if split>=0:
            assert np.array_equal(copy.frame(),world.frame())
        if world.choices and not world.down:
            break
        if x.closed and not world.down and (k!=2 or j+1>=QUIET):
            break
    if split>=0:
        assert fingerprint(x.page)==fingerprint(other.page)
    req=case["index"]<ACTIVE
    target=2 if k==3 else k
    took=world.choices
    wrong=bool(took and (not req or took!=[target]))
    made=bool(req and took==[target] and not world.down and not world.missed and world.selected==target)
    okay=made if req else not bool(proposed or denied or took or world.down)
    if not okay:
        why=("held" if world.down else "blocked" if denied else "wrong" if wrong else
             "miss" if world.missed else "occluded" if explained else
             "unreadable" if x.closed==4 else "aborted" if x.closed else "timeout")
    assert proposed==world.attempts==len(took)
    wave=np.array(cmds,dtype=np.float32)
    return wave,dict(index=case["index"],kind=case["kind"],expected=k,enabled=int(actor.enabled),
              visible=first,chosen=-1 if not took else took[0],attempted=proposed+denied,applied=len(took),
              missing=losses,explained=explained,recovered=recovered,blocked=denied,
              wrong=int(wrong),denied=int(not req and not okay),held=int(world.down),miss=world.missed,
              closed=x.closed,needed=int(req),right=int(made),clean=int(okay),ticks=world.time,
              moved=int((np.linalg.norm(wave[:,:2],axis=1)>.1).sum()),why=why,
              fork=split,checked=live,motion=trace(wave),end=fingerprint(x.page))


def paired(desk,bank,q):
    a,r=visit(Retina(desk,False),bank,q)
    b,s=visit(Retina(desk,True),bank,q)
    stop=s["fork"] if s["fork"]>=0 else len(b)
    assert r["visible"]==s["visible"]
    assert np.array_equal(a[:stop],b[:stop])
    if s["fork"]<0 and not s["blocked"]:
        assert np.array_equal(a,b)
    return r,s
def original(root,arm,i,desk,bank):
    base=directory(root,arm,i)/"own"/"desk"
    source,_,_=verified()
    report=read(base/"result.json")
    assert read(base/"restart.json")["exam"]==digest(base/"result.json")
    rows=[]
    for stage in ("familiar","reworded"):
        for n in range(12):
            stats,letters,tapes=files(base/stage,n)
            assert digest(stats)==report["panels"][stage+str(n)]
            data=read(stats)
            assert data["text"]==digest(letters) and data["actions"]==digest(tapes)
            messages=read(letters)
            with np.load(tapes,allow_pickle=False) as reader:
                for side,r in enumerate(data["steps"]):
                    j=2*n+side
                    case=source[stage][j]
                    if "write" not in r:
                        continue
                    cursor,doc=replay_scene(bank,case,"intro",None,"",reader[str(side)+"intro"],
                                     r["intro"],messages[str(side)+"intro"])
                    world=Reading(bank,scene(case,"write"),case["write"],doc,cursor=cursor)
                    visit=r["write"]
                    cmds=reader[str(side)+"write"]
                    assert trace(cmds)==visit["moved"]
                    patch=unlit()
                    for command in cmds[:visit["menu"]]:
                        frame=world.frame()
                        patch=advance(frame,locate(frame),patch)
                        world.step(command)
                    assert sha256(world.frame().tobytes()).hexdigest()==visit["exit_screen"]
                    k=visit["choice"]
                    problem=visit["closed"]==4 and k in (0,1,3)
                    lit=hidden=held=False
                    if problem:
                        lit=fresh(world.frame(),desk,k)
                        hidden=locate(world.frame()) is not None and aim(desk.w,world.render(),k) is not None
                        held=aim(desk.w,covered(world.frame(),patch),k) is not None
                    rows.append(dict(stage=stage,index=j,choice=k,ticks=visit["menu"],
                       closed=visit["closed"],pressed=visit["menu_hits"],motion=visit["moved"],
                       problem=int(problem),visible=int(lit),unmasked=int(hidden),
                       explained=int(hidden and not lit),filled=int(held)))
    return rows


def run(root,arm,i):
    base=folder(root,arm,i)
    base.mkdir(exist_ok=True)
    params=config(arm,i)
    save(base/"settings.json",params)
    actor,bank,who=assemble_model(root,arm,i)
    path=base/"isolated.json"
    if not path.exists():
        rows=[]
        t=time.monotonic()
        for q in planned():
            rows.extend(paired(actor,bank,q))
        store(path,dict(config=sig(params),hand=sig(who["hand"]),rows=rows,
                        seconds=time.monotonic()-t))
    result=read(path)
    assert result["config"]==sig(params) and result["hand"]==sig(who["hand"])
    receipt=original(root,arm,i,actor,bank)
    save(base/"audit.json",dict(source=digest(path),details=receipt))
    print(arm,i,len(result["rows"]),len(receipt),round(result["seconds"],2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    with torch.inference_mode():
        run(a.root,a.arm,a.seed)
