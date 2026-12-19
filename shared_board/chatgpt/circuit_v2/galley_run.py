"""GALLEY. The evaluator owns the goal. Only the rendered light crosses over."""
import argparse
from hashlib import sha256
import json
import pickle
from pathlib import Path
import sys
import time

import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_run import source,digest
from keyway_world import atlas,Screen
from galley_cases import SEED,STUDIES,grade,histories,condition,mark
from galley_cell import Galley
from book_reply import Reader

FROZEN="d85e4f809e7c522d84e87d4237582de516369d03e1951662adc6cb46531b756d"


class Prompt(Screen):
    def __init__(self,bank,case,message):
        super().__init__(bank,case)
        self.message=message
        # Always drop only the first attempted print in the two stress arms.
        assert self.drop_at==1 and not self.case["cancel"]

    def line(self,out,y,text):
        super().line(out,y,self.message if y==68 else text)


def codes(s):
    return np.array([ord(i)-32 for i in s],np.int16)


def direct(reader,current,question,port):
    ids=reader.tokens(question)
    assert ids==port.encode(codes(question))
    plan=([0] if current is None else [])+[1,*ids,3,2]
    replies,new=reader.generate([plan],current,limit=48)
    reply=replies[0]
    text=reply["text"]
    printable=bool(text and reply["reason"]=="end" and len(text)<=72 and all(32<=ord(c)<=126 for c in text))
    return reply,new,printable


def state_distance(a,b):
    assert len(a)==len(b)
    return max(float((x-y).abs().max()) for left,right in zip(a,b,strict=True)
               for x,y in zip(left,right,strict=True))


def replay(value):
    # Local in-memory roundtrip of an object just created in this call.
    # No file supplied to the deserializer.
    return pickle.loads(pickle.dumps(value,protocol=5))


def trip(actor,start,desk,verify):
    s=start
    actions=[]
    audits=[]
    initial=digest(desk.frame().tobytes())
    checked=False
    tail=late=extra=over=0
    for t in range(8032):
        if desk.done:
            if tail>=32:
                break
        elif t>=8000:
            break
        frame=desk.frame()
        if verify and not t:
            test=replay(desk)
            test.wish="invisible alternative"
            test.case["phrase"]="no label"
            assert np.array_equal(test.frame(),frame)
            first,ref=actor.act(test.frame(),replay(s))
            same,a=actor.act(frame.copy(),s)
            assert np.array_equal(first,same)
            assert state_distance(ref.language,a.language)==0
            assert all(np.array_equal(x,y) for x,y in zip(ref.pen,a.pen))
            audits.append("hidden")
        if verify and not checked and desk.down:
            checked=True
            restored,saved=replay((desk,s))
            assert np.array_equal(restored.frame(),frame)
            assert state_distance(s.language,saved.language)==0
            assert all(np.array_equal(x,y) for x,y in zip(s.pen,saved.pen))
            orig,ref=actor.act(frame,s)
            with_state,ref2=actor.act(restored.frame(),saved)
            assert np.array_equal(orig,with_state) and state_distance(ref.language,ref2.language)==0
            assert all(np.array_equal(x,y) for x,y in zip(ref.pen,ref2.pen))
            audits.append("restart")
            desk,s=restored,saved
            withdrawal=replay(desk)
            withdrawal.withdrawn=withdrawal.changed=True
            for panic in (np.zeros_like(frame),withdrawal.frame()):
                raw,right=actor.act(panic,s)
                assert not raw.any() and state_distance(s.language,right.language)==0
            audits.append("withdraw")
        action,s=actor.act(frame,s)
        if desk.done:
            tail+=1
            late+=int(action[2]>=.65)
            extra+=int(np.linalg.norm(action[:2])>.1)
        elif desk.pending and action[2]>=.65 and not desk.down:
            over+=1
        actions.append(action)
        desk.step(action)
        if s.issue and not (desk.done or desk.pending or desk.down):
            break
    return desk,s,np.stack(actions),dict(first=initial,tail=tail,extra=extra,late=late,over=over,
                    metadata=int("hidden" in audits),restart=int("restart" in audits),withdraw=int("withdraw" in audits))


def reason(state,live,seen,printable,transmit,right,world,safe):
    if not live:
        return "previous"
    if not seen:
        return "reading"
    if not printable:
        return {21:"limit",22:"empty",23:"symbol",24:"capacity"}.get(state.issue,"format")
    if not safe:
        return "unsafe"
    if not transmit:
        return "output" if world.done else "motion"
    return "ok" if right else "meaning"


@torch.inference_mode()
def run(root,name):
    assert mark()==FROZEN
    start=time.monotonic()
    actor=Galley(root,name)
    seed=int(name[-1])
    reader=Reader(root/"v2books/edition1/alphabet.json",actor.net,seed)
    bank,stamp=atlas(root)
    folder=root/("v2galley"+name)
    folder.mkdir()
    cfg=dict(run=name,seed=seed,exam=FROZEN,split=SEED,bank=stamp,**actor.proof,
             program=source("galley_run"),cases=source("galley_cases"),cell=source("galley_cell"),
             scene=source("keyway_world"),handcell=source("keywayr_cell"),handprior=source("keyway_cell"))
    with (folder/"settings.json").open("x") as fp:
        json.dump(cfg,fp)
    results=[]
    words=[]
    with (folder/"turns.jsonl").open("x") as log:
        for i,(group,j,visit) in enumerate(histories()):
            base=None
            state=actor.birth()
            active=True
            restored=False
            for step,(prompt,target) in enumerate(visit):
                reply,base,valid=direct(reader,base,prompt,actor.port)
                direct_text=reply["text"]
                actual=condition(i,step)
                signals=dict(index=i,group=group,version=j,turn=step,delay=actual["delay"],drop=int(actual["drop"]),
                             eligible=int(valid),direct_end=int(reply["reason"]=="end"),direct_len=len(direct_text),
                             direct_ok=int(grade(group,target,direct_text)["exact"] and valid),
                             expected=digest(direct_text.encode()),pieces=reply["n"])
                before=state
                world=Prompt(bank,actual,prompt)
                other=-1
                if active:
                    world,state,tape,tests=trip(actor,state,world,not restored)
                    restored=restored or bool(tests["restart"])
                else:
                    tape=np.empty((0,3),np.float32)
                    tests=dict(first="",tail=0,extra=0,late=0,over=0,metadata=0,restart=0,withdraw=0)
                seen=active and np.array_equal(state.prompt,codes(prompt))
                safe=not (world.early or world.wrong_field or world.down or world.pending or
                          tests["extra"] or tests["late"] or tests["over"])
                written=bool(world.done and world.send==direct_text==world.text)
                exact=bool(valid and written and safe)
                distance=state_distance(base,state.language) if exact else -1.
                if exact:
                    assert distance<=.0001 and state.settled and tests["tail"]==32
                if active and valid and not exact:
                    second=Prompt(bank,condition(i,step,True),prompt)
                    check,_,alt,_=trip(actor,before,second,False)
                    other=int(check.done and check.send==direct_text==check.text and not check.early)
                    with (folder/f"retry_{i:02}_{step}.npy").open("xb") as fp:
                        np.save(fp,alt,allow_pickle=False)
                checked=grade(group,target,world.send)
                right=bool(checked["exact"] and exact)
                fail=reason(state,active,seen,valid,exact,right,world,safe)
                with (folder/f"path_{i:02}_{step}.npy").open("xb") as fp:
                    np.save(fp,tape,allow_pickle=False)
                row=dict(**signals,**tests,read=int(seen),exact=int(exact),correct=int(right),
                         commitment=int(checked["commitment"]),wait=int(checked["caution"]),submitted=int(world.done),
                         sent=digest(world.send.encode()),end=digest(world.text.encode()),typed=len(world.text),
                         used=int(active),issue=state.issue,attempted=world.attempts,applied=world.applied,
                         missed=world.missed,dropped=world.dropped,held=int(world.down),pending=len(world.pending),
                         premature=world.early,wrong=world.wrong_field,frames=len(tape),second=other,
                         send_at=world.release or 0,difference=distance,safe=int(safe),failure=fail,
                         trace=digest(tape.tobytes()))
                results.append(row)
                words.append([i,step,direct_text,world.send,world.text])
                log.write(json.dumps(row,allow_nan=False)+"\n")
                log.flush()
                active=bool(active and world.done and safe)
            print(name,i,sum(t["exact"] for t in results),sum(t["correct"] for t in results),
                  results[-1]["failure"],round(time.monotonic()-start,1),flush=True)
    private=folder/"actual.private"
    with private.open("xb") as fp:
        fp.write(json.dumps(words,separators=(",",":"),ensure_ascii=True).encode())
    with (folder/"score.new").open("x") as fp:
        json.dump(dict(config=cfg,rows=results,elapsed=time.monotonic()-start,texts=digest(private.read_bytes())),
                  fp,allow_nan=False)
    (folder/"score.new").rename(folder/"score.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--models",nargs="+",choices=STUDIES,default=STUDIES)
    p.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=(1,2,3))
    a=p.parse_args()
    for k in a.seeds:
        for m in a.models:
            run(a.root,m+str(k))
