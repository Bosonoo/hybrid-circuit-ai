"""Autonomous RGB-only lesson, question, focus, keyboard and submission in the private fixture."""
import argparse
import io
import json
import sys
import time
from hashlib import sha256
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from envelope_cell import Envelope,Live
from envelope_role import init,Bank
from envelope_check import sameness
from envelope_world import create,groups,FIXTURE
from parcel_world import optical,mark
from postmark_cell import Trace
from postmark_surface import Frame
from visitkeys import reference


LIMIT=640


def roundtrip(s):
    # No executable checkpoint format. Preserve shapes, types and all stores.
    state=tuple(s.roles)+tuple(s.hand)+tuple(s[2:])
    packet=io.BytesIO()
    np.savez(packet,*state)
    packet.seek(0)
    with np.load(packet,allow_pickle=False) as z:
        c=[z[k] if z[k].ndim else z[k].item() for k in z.files]
    loaded=Live(Bank(*c[:2]),Trace(*c[2:-3]),*c[-3:])
    assert sameness(loaded,s)
    return loaded


def intended(desk,word):
    if desk.page=="lesson":
        return "next"
    if not desk.focus:
        return "field"
    return word[len(desk.text)] if len(desk.text)<3 else "send"


def run_case(f,policy,plan,rev,idx,condition):
    desk=create(f,plan,rev,idx)
    opposite=create(f,plan,1-rev,idx)
    gold=opposite._gold if condition=="swap" else desk._gold
    eye=Frame(f)
    live=policy.initial()
    dials=[]
    presses=[]
    releases=[]
    records=[]
    changed=0
    taught=0
    focused=0
    saw=0
    measured=0
    readback=0
    failure=""
    check_resume=False
    contact=0
    vetoes=0
    after=0
    first_image=""
    memory=""
    prev_tape=[]
    start=time.perf_counter()
    while desk.t<LIMIT and desk.page!="done":
        rgb=eye.frame(desk)
        if desk.t in (0,taught,focused):
            assert np.array_equal(rgb,np.asarray(desk.frame()))
        if condition=="blank" and desk.page=="lesson":
            rgb=rgb.copy()
            rgb[158:262,56:732]=255
        if check_resume:
            first_image=mark(rgb)
            # Restart the electrical state with no physical action.
            recovered=roundtrip(live)
            assert sameness(policy.tick(rgb,recovered),policy.tick(rgb,live))
            live=recovered
            check_resume=False
            if condition=="erase":
                live=live._replace(roles=init())
            if condition=="swap":
                fresh=policy.tick(np.asarray(opposite.frame()),policy.initial())[1]
                live=live._replace(roles=fresh.roles)
            memory=mark(live.roles.bank)
            after=1
        drive,live,veto=policy.tick(rgb,live)
        vetoes+=veto
        if desk.t==taught and taught:
            saw=int(live.events[2])
            measured=int(np.array_equal(live.contacts.argmax(1),optical(gold+".")[0,:3]-1))
            if not measured:
                failure=failure or "answer"
        dials.append(drive)
        was=desk.down
        edits=desk.edits
        expected=intended(desk,gold)
        desk._step(*map(float,drive))
        if not taught:
            prev_tape.append(drive)
        if not was and desk.down:
            good=desk.pressed==expected
            presses.append(int(good))
            if not good:
                failure=failure or "wrong_contact"
        if was and not desk.down:
            releases.append(desk.t)
        if not taught and desk.page=="answer":
            taught=desk.t
            check_resume=True
        if not focused and desk.focus:
            focused=desk.t
        if edits<desk.edits:
            if condition=="alter" and not changed:
                desk.text="z" if gold[0]!="z" else "y"
                changed=1
            records.append(desk.t)
            if not gold.startswith(desk.text):
                readback+=1
                failure=failure or "edit"
        if desk.misses:
            failure=failure or "miss"
        if desk.premature:
            failure=failure or "early"
        if desk.pending and desk.down:
            failure=failure or "overlap"
        if live.hand.ready and not contact:
            contact=sum(int(np.array_equal(live.hand.field[j],f.center(desk.keys[ch]))) for j,ch in enumerate(gold))
        if desk.t>1:
            assert not desk.down or desk.pressed is not None or not all(presses)
    s=desk.score()
    sent=s["submitted"] is not None
    correct=s["submitted"]==gold
    q=s["edits"]==3 and len(presses)==len(releases)==6+int(plan["drop"])
    passed=bool(q and correct and all(presses) and not failure and taught and focused and saw and measured and after
                and not (desk.down or desk.pending or desk.misses or readback or desk.premature))
    tape=np.stack(dials)
    assert tape.shape==(desk.t,3) and np.isfinite(tape).all() and tape.dtype==np.float32
    if condition=="blank":
        failure="quiet" if not np.any(tape) else "unwanted"
    elif condition=="alter":
        failure="veto" if changed and not sent and len(presses)==3 else "missed_veto"
    elif not passed and not failure:
        failure="lesson" if not taught else ("focus" if not focused else "unfinished")
    return dict(condition=condition,group=plan["group"],layout=plan["layout"],fresh=int(plan["fresh"]),
                left=int(plan["left"]),receive=int(plan["receive_form"]),drop=int(plan["drop"]),
                delay=plan["delay"],reverse=rev,role=idx,limit=LIMIT,ticks=desk.t,next=taught,
                focus=focused,proposal=measured,contact=contact,restored=after,read=saw,
                sent=int(sent),exact=int(correct),offtarget=presses.count(0),presses=len(presses),
                edits=s["edits"],wrong=readback,releases=len(releases),pending=len(desk.pending),early=desk.premature,
                held=int(desk.down),misses=desk.misses,vetoes=vetoes,rest=memory,screen=first_image,
                prefix=mark(np.stack(prev_tape)),path=mark(tape),passed=int(passed),
                failure=failure or "ok",seconds=time.perf_counter()-start),tape


def schedule(arm):
    for plan in groups():
        for rev in (0,1):
            for role in range(3):
                if arm=="primary":
                    yield plan,rev,role,"normal"
                elif arm=="challenge":
                    yield plan,rev,role,"swap"
                    yield plan,rev,role,"erase"
                elif rev==0 and not plan["drop"] and role==0:
                    yield plan,rev,role,"blank"
                    yield plan,rev,role,"alter"


def run(f,root,kind,seed,arm):
    hand=Envelope(root,kind,seed)
    proof=json.loads((root/("v2envelopelook"+kind+str(seed))/"check.json").read_bytes())
    assert proof["weights"]==hand.record["weights"] and proof["fixture"]==FIXTURE
    folder=root/("v2envelope"+arm+kind+str(seed))
    folder.mkdir()
    began=time.monotonic()
    rows=[]
    traces=[]
    with (folder/"attempts.jsonl").open("x",encoding="ascii") as log:
        for spec in schedule(arm):
            row,tape=run_case(f,hand,*spec)
            log.write(json.dumps(row,allow_nan=False)+"\n")
            log.flush()
            rows.append(row)
            traces.append(tape)
            if len(rows)==1 or len(rows)%24==0:
                print(arm,kind,seed,len(rows),sum(t["passed"] for t in rows),row["failure"],row["ticks"],
                      round(time.monotonic()-began,2),flush=True)
    path=folder/"paths.npz"
    with path.open("xb") as o:
        np.savez_compressed(o,*traces)
    result=dict(seed=seed,kind=kind,arm=arm,rows=rows,elapsed=time.monotonic()-began,
                **hand.record,fixture=FIXTURE,trace=sha256(path.read_bytes()).hexdigest(),
                source={q:sha256(Path(__file__).with_name(q+".py").read_bytes()).hexdigest()
                        for q in ("envelope_cell","envelope_role","envelope_eye","envelope_run",
                                  "envelope_world","postmark_cell","postmark_surface","porthole_cell")})
    temp=folder/"result.new"
    with temp.open("x") as out:
        json.dump(result,out,allow_nan=False)
    temp.rename(folder/"result.json")


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("fixture",type=Path)
    q.add_argument("root",type=Path)
    q.add_argument("kind",choices=("rc","gru"))
    q.add_argument("seed",type=int,choices=(1,2,3))
    q.add_argument("arm",choices=("primary","challenge","safety"))
    a=q.parse_args()
    run(reference(a.fixture),a.root,a.kind,a.seed,a.arm)
