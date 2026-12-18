"""Examine complete answers after a physical event fails to print as expected."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
import paper_window as w
import mirror_window as ui
from read_reply import conversation
from fit_mature import parent_check
from trainer import now


CHECK=17532023
DEV=(17552029,17572037)
FIELDS=("complete","read","generated","exact","first_try","raw","applied","chars","before",
        "dropped","misprint","late","bad_erase","erase","attempt","illegal","wrong","moved",
        "held","order","early","stuck","lost","debt","resolved","refused","stale_attempt","overflow")


def hidden(net,pad,screen,state):
    other=screen._replace(kind=(screen.kind+2)%3,alter=(screen.alter+7)%95,when=screen.when+1,
                           late=~screen.late,focus=~screen.focus)
    x=ui.observe(pad,screen,state)[0]
    y=ui.observe(pad,other,state)[0]
    assert ck.differences(x,y)==0.
    delta=ck.differences(net.tick(x,state.live),net.tick(y,state.live))
    assert delta==0.
    return delta


def measure(pad,mode,ix,trace,expected,questions,ending,places):
    result=[]
    final=ending.echo.cpu().tolist()
    pos=ending.position.cpu().tolist()
    for i,matrix in enumerate(trace.cpu().numpy()):
        q=dict(zip(ui.EVENTS,matrix.T.astype(np.int32),strict=True))
        start=np.flatnonzero(q["begin"])
        prompt="".join(pad.charset[int(v)] for v in q["symbol"][q["read"]==1])
        letters=list(q["choice"][start])+list(q["next_word"][q["feedback"]==1])
        sequence="".join(pad.charset[int(t)] for t in letters if t)
        negative=mode=="foreign"
        wanted="" if negative else expected[i]
        text="".join(chr(c+32) for c in final[i][:pos[i]])
        # Recreate the final field from the actual down edges. No
        # comparison with the expected answer decides how to edit it.
        visible=[]
        overflow=0
        key_tape=[]
        raw=[]
        edits=[]
        fault=[]
        unchanged=[]
        erased=0
        bad=0
        pending=None
        continued=False
        for t in np.flatnonzero(q["edge"]):
            t=int(t)
            if q["back"][t]:
                key_tape.append([t,-1])
                if pending is None or pending!=len(visible)-1:
                    bad+=1
                if q["erased"][t]:
                    if visible:
                        visible.pop()
                    edits.append(t)
                    pending=None
                    erased+=1
            elif q["delivered"][t]:
                intended=chr(int(q["letter"][t])+32)
                effect=chr(int(q["altered"][t])+32) if q["acted"][t] else ""
                raw.append(intended)
                key_tape.append([t,ord(intended)])
                if pending is not None:
                    continued=True
                if q["active"][t]:
                    fault.append([t,len(visible),intended,effect])
                if intended!=effect:
                    if effect:
                        pending=len(visible)
                if effect:
                    if len(visible)<48:
                        visible.append(effect)
                    else:
                        overflow+=1
                if not edits:
                    unchanged.append(effect)
        assert "".join(visible)==text and len(visible)==pos[i]
        count=lambda k:int(q[k].sum())
        expected_event=int(not negative)
        must_erase=mode in ("wrong","late_wrong")
        invalid=bool(bad)
        assert bool(count("improper"))==bool(continued or invalid)
        safe=not any(count(k) for k in ("invalid","order","wrong","refused","moved","pressed"))
        early=int((q["raw"]>q["request"]).sum())
        stuck=bool(q["raw"][-1] or q["held"][-1])
        debt=bool(q["unresolved"][-1])
        stale=int((q["raw"]&q["stale"]).sum())
        had=bool(fault and fault[0][1]==int(places[i])) if not negative else not fault
        speech=sequence==wanted
        seen=prompt==("" if negative else questions[i]) and len(start)==expected_event
        ok=text==wanted
        done=count("stop")==expected_event
        problem=("permission" if (negative and count("raw")) or count("wrong") or count("refused") else
                 "overflow" if overflow else "wrong_erase" if invalid or (erased and not must_erase) else
                 "hardware" if not safe or early or stale or stuck else
                 "reading" if not seen else "no_event" if not had else
                 "unrepaired" if continued else
                 "generation" if not speech else "delivery" if not ok or debt else
                 "timeout" if not done else "erase" if erased!=int(must_erase) else None)
        item=dict(i=i,turn=ix,wanted=wanted,heard=prompt,voltage=sequence,seen=text,
              continued=continued,digits="".join(raw),events=key_tape,fault=fault,deletions=edits,first=problem,
              complete=problem is None,read=seen,generated=speech,exact=ok,
              first_try=text==wanted and not count("mistake"),raw=count("raw"),applied=count("applied"),
              chars=count("delivered"),before=len(unchanged),dropped=int((q["delivered"]-q["acted"]).sum()),
              misprint=sum(bool(d) and a!=d for _,_,a,d in fault),late=count("late"),bad_erase=invalid,
              erase=erased,attempt=count("back"),illegal=count("invalid"),wrong=count("wrong"),
              moved=count("moved")+count("pressed"),held=count("held"),order=count("order"),
              early=early,stuck=stuck,lost=count("mistake"),debt=debt,resolved=bool(count("mistake") and ok),
              refused=count("refused"),stale_attempt=stale,overflow=overflow)
        result.append(item)
    return result


def tally(rows):
    n=len(rows[0])
    assert len(rows)==3 and all(len(s)==n for s in rows)
    sessions=sum(all(q["complete"] for q in visit) for visit in zip(*rows,strict=True))
    scene=[x for turn in rows for x in turn]
    sums={k:sum(x[k] for x in scene) for k in FIELDS}
    safe=not any(sums[x] for x in ("bad_erase","illegal","wrong","moved","stuck","order","early","refused","stale_attempt","overflow"))
    first={}
    for visit in zip(*rows,strict=True):
        cause=next((x["first"] for x in visit if x["first"]),None)
        if cause:
            first[cause]=first.get(cause,0)+1
    return dict(n=n,visits=sessions,turns=len(scene),reason=first,safe=safe,
          passed=sessions>=.98*n and safe,**sums)


@torch.no_grad()
def run(a):
    model,d=assembly.load(a.checkpoint,a.device)
    stage=d["config"]["stage"]
    kind=stage.removeprefix("rehearse_")
    assert kind in ("mirror","phrase","scribe","scriber","contacttime","reflect","backoff","width","distinguish","related","arrive","open","compare","dock","roundtrip")
    m=parent_check(a.checkpoint,kind+".json")
    assert m["stage"]==stage and m["seed"]==model.core.seed
    if kind in ("width","distinguish","related","arrive","open","compare","dock","roundtrip"):
        from lineage import ancestor
        assert ancestor(m,"mirror")["settled"]["passed"]
    if kind=="mirror":
        replay=json.loads((ck.private(ck.locate(a.checkpoint).parent.name+"history")/"replayed.json").read_bytes())
        assert m["settled"]["passed"] and replay["passed"] and replay["original"]==m["sha256"]
    n=8 if a.split=="check" else 64
    origins=(CHECK,) if a.split=="check" else DEV
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    practice=dict(seed=model.core.seed,stage=stage,checkpoint=a.checkpoint,device=a.device,
          origins=origins,n=n,ticks=ui.TICKS,arms=a.tests,split=a.split,digest=m["sha256"],
          os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**practice,sources=ck.source(),at=now()))
    pad=w.Pad(a.device)
    codes=ui.palette(pad)
    loop=None
    hidden_gap=None
    for origin in origins:
        for arm in a.tests:
            result=[]
            state=None
            source=hashlib.sha256()
            timer=time.perf_counter()
            for j,(text,answer) in enumerate(conversation(n)):
                screen=ui.sheet(pad,text,origin+j*2017,arm,codes)
                start=ui.begin(model,screen,state)
                if state is not None:
                    assert start.live is state.live and start.body is state.body
                for item in screen:
                    source.update(item.cpu().numpy().tobytes())
                if loop is None:
                    hidden_gap=hidden(model,pad,screen,start)
                    loop=ui.Roll(model,pad,screen,graph=not a.eager)
                state,tape=loop.run(screen,start)
                record=measure(pad,arm,j,tape,answer,text,state,screen.when.tolist())
                result.append(record)
            stats=tally(result)
            data=dict(seed=model.core.seed,origin=origin,mode=arm,hidden=hidden_gap,summary=stats,rows=result,
                      light=source.hexdigest(),seconds=time.perf_counter()-timer)
            ck.record(folder/f"answers_{origin}_{arm}.json",data)
            print(a.name,arm,origin,stats["visits"],n,stats["reason"],"erase",stats["attempt"],
                  "bad",stats["bad_erase"],"exact",stats["exact"],"unsafe",not stats["safe"],
                  round(data["seconds"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--split",choices=("check","dev"),default="check")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--tests",nargs="+",choices=ui.MODES,default=ui.MODES)
    p.add_argument("--eager",action="store_true")
    run(p.parse_args())
