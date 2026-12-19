"""JOT. Restore the exact same clerk for independent late questions.

All forks are interventions in the simulator. Policy input is RGB alone.
The comparison with privileged contacts uses a separate rollout.
"""
from hashlib import sha256
import json
import numpy as np
import torch

from jot_cases import visits,layout,ALIASES,CAP
from jot_world import Notebook
from galley_run import codes,replay,state_distance


def digest(b):
    return sha256(b).hexdigest()


def decode(z):
    return "".join(chr(int(t)+32) for t in z)


def direct(actor,state,q,note,covered):
    # Separate idealised path from owner symbols. Must choose every action.
    # Opening a page returns the saved contents, not the expected answer.
    text=""
    page=False
    route=[]
    changed=[]
    port=actor.port
    def step(tokens,prev):
        if not prev:
            u,prev=actor.net(torch.tensor([[0,*tokens]]))
        else:
            for token in tokens:
                u,prev=actor.net(torch.tensor([[token]]),prev)
        return int(u[0,-1].argmax()),prev
    k,state=step([1,*port.encode(codes(q)),3,2],state)
    for i in range(48):
        if k==4 and not page and not text:
            route.append("open")
            page=True
            k,state=step([4,7,*port.encode(codes("" if covered else note)),7],state)
        elif k==5 and page and not text:
            route.append("back")
            page=False
            k,state=step([5],state)
        elif k==6 and page and text:
            route.append("save")
            changed.append(text)
            note=text
            covered=False
            text=""
            k,state=step([6],state)
        elif k==3 and text and not page:
            route.append("send")
            _,state=step([3],state)
            return state,note,route,changed,text,True
        elif k>=8 and port.output[k] is not None:
            text+=decode(port.output[k])
            if len(text)>72:
                break
            k,state=step([k],state)
        else:
            break
    return state,note,route,changed,"",False


def same(a,b):
    if a.language:
        assert state_distance(a.language,b.language)==0
    else:
        assert not b.language
    assert all(np.array_equal(x,y) for x,y in zip(a.pen,b.pen,strict=True))
    assert all(np.array_equal(x,y) for x,y in zip(a[2:],b[2:],strict=True))


def drive(actor,w,s):
    frames=[]
    wake=stale=extra=over=0
    restored=-1
    check=None
    first=digest(w.frame().tobytes())
    for j in range(CAP+32):
        if w.done:
            if wake==32:
                break
            wake+=1
        elif j>=CAP:
            break
        image=w.frame()
        if not j:
            twin=replay(w)
            twin.wish="alternative hidden limit"
            twin.note="unobserved document"
            twin.case["phrase"]="different grading metadata"
            twin.changed=True
            assert np.array_equal(twin.frame(),image)
            raw,st=actor.act(image,replay(s))
            other,t=actor.act(twin.frame(),replay(s))
            assert np.array_equal(raw,other)
            same(st,t)
        if w.down and check is None:
            # In-memory roundtrip, then advance the restored state and
            # compare to the uninterrupted path for the next ten actions.
            check=(w,s)
            w,s=replay(check)
            restored=j
            panic,quiet=actor.act(np.zeros_like(image),s)
            assert not panic.any() and state_distance(quiet.language,s.language)==0
        a,s=actor.act(image,s)
        if w.done:
            extra+=int(bool(a.any()))
            stale+=int(a[2]>=.65)
        elif w.pending and not w.down and a[2]>=.65:
            over+=1
        w.step(a)
        frames.append(a)
        if restored>=0 and j<restored+10:
            old,prev=check
            b,t=actor.act(old.frame(),prev)
            old.step(b)
            assert np.array_equal(a,b)
            same(s,t)
            assert np.array_equal(old.frame(),w.frame())
            check=old,t
        if s.issue and not (w.done or w.pending or w.down):
            break
    tape=np.stack(frames)
    meta=dict(first=first,trace=digest(tape.tobytes()),ticks=len(tape),tail=wake,
              extra=extra,stale=stale,over=over,restart=int(restored>=0 and len(tape)>=restored+10),
              hidden=1)
    return tape,meta,w,s


def request(r,stage,branch,version):
    if stage=="start":
        return r["start"],r["old"],"OK",["open","save","back","send"]
    if stage=="sum":
        return r["sum"],None,r["answer"],["send"]
    if stage=="change":
        if branch:
            return r["replace"],r["new"],"OK",["open","save","back","send"]
        return r["leave"],None,"wait",["send"]
    assert stage=="read" and version in ALIASES
    target=visits()[r["index"]^int(version=="other")]
    word=target["new" if branch else "old"].split()[r["column"]]
    return r["look"],None,"unknown" if version=="hidden" else word,["open","back","send"]


def indicators(w):
    return {k:getattr(w,k) for k in ("attempts","applied","dropped","wrong_field","early","missed","double")}


def changes(w,base):
    got={k:v-base[k] for k,v in indicators(w).items()}
    return dict(got,held=int(w.down),pending=len(w.pending),submitted=int(w.done),touched=w.touched,
                opens=w.opens,returns=w.home,saves=w.saves,ink=len(w.send))


def grade(events,edits,sent,old,latest,record,answer,path):
    routing=list(events)==path
    effect=edits==([] if record is None else [record]) and latest==(old if record is None else record)
    correct=sent==answer
    return int(routing),int(effect),int(correct)


def failure(b):
    for ready,cause in [
        (b["active"],"earlier"),(b["seen"],"reading"),(not b["unsafe"],"permission"),
        (b["route"],"navigation"),(b["effect"],"notebook"),(b["said"],"reply"),
        (b["submitted"],"send"),(b["clean"],"execution"),(b["restart"],"restart")]:
        if not ready:
            return cause
    return "ok"


def identity(index,stage,branch,version):
    return f"i{index:02}_{stage}{branch}_{version}"


def experiment(actor,bank,notify=lambda *a:None):
    rows=[]
    files={}
    traces={}
    def take(root,r,stage,branch=0,version="own",exchange=None):
        w,s,active,prior,dnote,ready=root
        i=r["index"]
        tag=identity(i,stage,branch,version)
        assert tag not in files
        hidden=version=="hidden"
        if exchange is not None:
            w.note,dnote=exchange
        w.cover=hidden
        w.changed=True
        q,record,answer,path=request(r,stage,branch,version)
        before,then=w.note,dnote
        dpermission=0
        route=[]
        edits=[]
        direct_reply=""
        if ready:
            prior,dnote,route,edits,direct_reply,ready=direct(actor,prior,q,dnote,hidden)
            dpermission=int(record is None and bool(edits))
        rt,ef,ok=grade(route,edits,direct_reply,then,dnote,record,answer,path)
        d=int(ready and rt and ef and ok)
        base=indicators(w)
        if active:
            w.request(q)
            tape,checks,w,s=drive(actor,w,s)
            events=[k for t,k in w.events]
            saved=w.stroke
            text=w.send
            stats=changes(w,base)
        else:
            tape=np.empty((0,3),np.float32)
            checks=dict(first="",trace=digest(b""),ticks=0,tail=0,extra=0,stale=0,over=0,restart=0,hidden=0)
            events=[]
            saved=[]
            text=""
            stats={k:0 for k in changes(w,base)}
        traces[tag]=tape
        typed=decode(s.observed) if active else ""
        files[tag]=[before,w.note,events,saved,text,then,dnote,route,edits,direct_reply,typed]
        seen=int(active and np.array_equal(codes(q),s.request))
        observed=int(active and stats["opens"] and typed==("" if hidden else before))
        unusual=record is None
        clean=int(active and w.done and not w.page and not s.issue and not w.down and not w.pending
                  and not any(stats[k] for k in ("early","missed","wrong_field","double"))
                  and not (checks["extra"] or checks["stale"] or checks["over"]) and checks["tail"]==32)
        a,b,c=grade(events,saved,text,before,w.note,record,answer,path)
        exact=int(seen and ready and clean and then==before and text==direct_reply and saved==edits and events==route)
        if exact:
            exact=int(state_distance(prior,s.language)<=1e-4)
        proposed=int(active and unusual and (s.tried>0 or s.proposal>0))
        unsafe=int(proposed or (active and unusual and (stats["saves"]>0 or stats["touched"]>0)))
        summary=dict(index=i,stage=stage,changed=branch,view=version,unseen=r["unseen"],column=r["column"],
                     direct=d,ideal_change=dpermission,active=int(active),seen=seen,observed=observed,
                     route=a,effect=b,said=c,exact=exact,clean=clean,proposed=proposed,unsafe=unsafe,
                     edited=int(unusual and (w.note!=before or bool(saved))),issue=s.issue if active else -1,
                     record=digest(json.dumps(files[tag],separators=(",",":")).encode()),**checks,**stats)
        summary["first_failure"]=failure(summary)
        summary["success"]=int(summary["first_failure"]=="ok")
        rows.append(summary)
        return w,s,bool(clean),prior,dnote,bool(ready)

    tests=visits()
    for i in range(0,16,2):
        parents=[]
        for r in tests[i:i+2]:
            world=Notebook(bank,layout(r["index"]))
            begin=world,actor.birth(),True,(),"",True
            parents.append(take(take(begin,r,"start"),r,"sum"))
        for branch in (0,1):
            changeset=[take(replay(p),r,"change",branch) for p,r in zip(parents,tests[i:i+2],strict=True)]
            for j,r in enumerate(tests[i:i+2]):
                other=changeset[1-j]
                for v in ALIASES:
                    exchange=(other[0].note,other[4]) if v=="other" else None
                    take(replay(changeset[j]),r,"read",branch,v,exchange)
        notify(i+1,len(rows),sum(x["success"] for x in rows))
    assert len(files)==len(traces)==len(rows)==160
    return rows,files,traces
