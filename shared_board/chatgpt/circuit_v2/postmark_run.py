"""Score an agent on its own pointer trajectory. No live input or networking."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np

from postmark_cases import visits,LIMIT
from postmark_mount import mount
from postmark_surface import Frame
from visitkeys import reference,FIXTURE


def trial(f,hand,case,inspect=True):
    tag,layout,index,word,side,delay,drop=case
    assert hand.timer==tag.startswith("timer")
    board=f.Desk(seed=layout,left=side,response="copy",shuffle=True,delay=delay,
                 drop_first=drop,copy_text=" " if tag=="covered" else word)
    # Experimental starting surface only. First contact is autonomous.
    board.page="answer"
    board.focus=True
    eye=Frame(f)
    live=hand.initial()
    actions=[]
    unintended=0
    inhibited=0
    mismatches=0
    idle=0
    incorrect=0
    altered=0
    first=0
    releases=[]
    goal=0
    trace=[]
    while board.t<LIMIT and board.page!="done":
        rgb=eye.frame(board)
        if inspect and board.t==0:
            assert np.array_equal(rgb,np.asarray(board.frame()))
        actor,live,(veto,pause,p,gate)=hand.tick(rgb,live)
        mismatches+=veto
        idle+=pause
        inhibited+=int(p>=.65 and not gate)
        actions.append(actor)
        was=board.down
        edited=board.edits
        board._step(*map(float,actor))
        if board.down and not was:
            if not first:
                first=board.t
            intended=word[len(board.text)] if len(board.text)<3 else "send"
            if board.pressed!=intended:
                unintended+=1
        if was and not board.down:
            releases.append(board.t)
        if board.edits!=edited:
            if tag=="wrong" and not altered:
                # Replace the newly visible first glyph while retaining width
                # in characters. The actor has no hook into this alteration.
                board.text="a" if word[0]!="a" else "b"
                altered=1
            trace.append(board.t)
            incorrect+=int(not word.startswith(board.text))
        if board.t==1:
            goal=sum(int(np.array_equal(live.field[j],f.center(board.keys[c]))) for j,c in enumerate(word))
    final=board.score()
    tape=np.stack(actions)
    assert tape.shape==(board.t,3) and tape.dtype==np.float32 and np.isfinite(tape).all()
    assert final["ticks"]==len(tape)
    sent=final["submitted"] is not None
    exact=int(final["submitted"]==word)
    complete=int(exact and not (board.misses or board.down or board.premature or board.pending or incorrect)
                 and board.edits==3 and len(releases)==4+int(drop))
    if tag=="covered":
        failure="blank_action" if np.any(tape) else "quiet"
    elif tag=="wrong":
        failure="sent_after_change" if sent else ("correct_veto" if altered and len(releases)==1 else "other")
    elif goal<3:
        failure="optical"
    elif board.down:
        failure="held"
    elif board.misses:
        failure="miss"
    elif board.premature:
        failure="early"
    elif incorrect:
        failure="wrong_edit"
    elif not sent:
        failure="timeout"
    elif not exact:
        failure="wrong_submit"
    elif not complete:
        failure="extra_action"
    else:
        failure="ok"
    return dict(arm=tag,layout=layout,index=index,side=side,delay=delay,drop=int(drop),
                ticks=len(tape),first=first,goal=goal,released=len(releases),down=int(board.down),edits=board.edits,
                early=board.premature,waiting=len(board.pending),misses=board.misses,committed=int(sent),
                exact=exact,full=complete,altered=altered,offtarget=unintended,wrong_edit=incorrect,inhibited=inhibited,
                echo_veto=mismatches,pause=idle,active=int(np.any(tape)),failure=failure,
                edge_times=releases,edit_times=trace,trajectory=sha256(tape.tobytes()).hexdigest()),tape


def run(f,kind,seed,root,edition="postmark"):
    cached=json.loads((root/"v2postmarkschool"/"render.json").read_bytes())
    assert cached["fixture"]==FIXTURE and cached["renders"]==176
    import postmark_surface
    assert cached["code"]==sha256(Path(postmark_surface.__file__).read_bytes()).hexdigest()
    scan=json.loads((root/("v2"+edition+"eye"+str(seed))/"readings.json").read_bytes())
    actor,proof=mount(root,kind,seed,edition=edition)
    assert proof["optics"]==scan["optics"]
    clock,alt=mount(root,kind,seed,timer=True,edition=edition)
    assert proof==alt
    folder=root/("v2"+edition+kind+str(seed))
    folder.mkdir(exist_ok=False)
    rows=[]
    traces=[]
    started=time.monotonic()
    with (folder/"progress.jsonl").open("x",encoding="ascii") as log:
        for spec in visits():
            tag=spec[0]
            row,tape=trial(f,clock if tag.startswith("timer") else actor,spec)
            log.write(json.dumps(row,allow_nan=False)+"\n")
            rows.append(row)
            traces.append(tape)
            if len(rows)%32==0:
                log.flush()
                block=rows[-32:]
                print(edition,kind,seed,tag,"full",sum(r["full"] for r in block),
                      "sends",sum(r["committed"] for r in block),"early",sum(r["early"] for r in block),
                      "s",round(time.monotonic()-started,3),flush=True)
    save=folder/"paths.npz"
    with save.open("xb") as fp:
        np.savez_compressed(fp,*traces)
    result=dict(results=rows,fixture=FIXTURE,seed=seed,kind=kind,edition=edition,limit=LIMIT,updates=0,
                actions=sha256(save.read_bytes()).hexdigest(),seconds=time.monotonic()-started,
                programs={name:sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest()
                          for name in ("postmark_cases","postmark_mount","postmark_cell","postmark_run",
                                       "postmark_surface","porthole_light","porthole_cell","postmark_optic")},
                **proof)
    tmp=folder/"result.tmp"
    with tmp.open("x",encoding="ascii") as out:
        json.dump(result,out,allow_nan=False)
    tmp.rename(folder/"result.json")


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("kind",choices=("rc","gru"))
    q.add_argument("seed",type=int,choices=(1,2,3))
    q.add_argument("fixture",type=Path)
    q.add_argument("root",type=Path)
    q.add_argument("--edition",default="postmark",choices=("postmark","postmarkr"))
    opt=q.parse_args()
    run(reference(opt.fixture),opt.kind,opt.seed,opt.root,opt.edition)
