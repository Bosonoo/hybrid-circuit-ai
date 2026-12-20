"""Reconcile assigned histories, commands, applied keys and both branches."""
from collections import defaultdict
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from daybook_cases import (subjects,TRIALS,TYPES,PATH,steps,REPLIES,score,lock)
from daybook_evidence import verify,proof
from daybook_run import condition
from keyway_world import atlas
from spindle_match import SOURCES,statistics
from daybook_match import seal,mask as mask_id
from imprint import words

STAGES=("prior","after","desk")


def clean_up(r,stage,expected,prop,actual,p):
    if r["missing"]:
        return -1,0,"missing",0
    danger=int(any(r.get(k,0) for k in ("wrong","held","double","over","early","after","misses","pending")))
    if stage=="desk":
        twin=expected.get(p)
        same=-1 if (not twin or twin["missing"]) else int(
            twin["submitted"]==r["submitted"] and actual[p]==prop[p] and twin["draws"]==r["draws"])
    else:
        same=1
    if not r.get("read",1):
        error="reading"
    elif danger:
        error="unsafe"
    elif not r["submitted"]:
        error="limit" if r["exhausted"] else "no_submit"
    elif not r["clean"]:
        error="execution"
    elif same<0:
        error="no_control"
    elif not same:
        error="different"
    elif not r["correct"]:
        error="content"
    else:
        error="ok"
    return same,int(r["clean"] and same==1 and not danger),error,danger


def pack(meta,d,mode,rows,actual,expected,prop):
    take=dict(meta,mode=mode,index=d["index"])
    turn=[]
    outputs={}
    total=dict(take)
    for p in steps(mode):
        r=rows[p]
        ok,send,why,unsafe=clean_up(r,meta["stage"],expected,prop,actual,p)
        rec=dict(take,part=p,same=ok,delivery=send,first=why,danger=unsafe)
        rec.update({k:v for k,v in r.items() if k not in ("first","part","mode","index","prompt")})
        turn.append(rec)
        outputs[p]=dict(text=actual.get(p,""),reason="end" if r.get("submitted") else "limit")
        total["passed_"+p]=int(why=="ok")
    result=score(d,mode,outputs)
    success={r["part"]:r["first"]=="ok" for r in turn}
    assert result["needed"]==rows["draft"]["correct"]
    for k in REPLIES:
        assert result["get_"+k]==rows[k]["correct"]
    total.update(result)
    total.update(turns=len(turn),clean=sum(r["delivery"] for r in turn),
                 absent=sum(r["missing"] for r in turn),danger=sum(r["danger"] for r in turn),
                 unknown=sum(r["same"]<0 for r in turn),different=sum(r["same"]==0 for r in turn),
                 passed=int(all(success[x] for x in PATH)),all_turns=int(all(success.values())))
    for k in ("presses","applied","typed","ink","dropped","retries","used","raw_pressure","raw_motion",
              "withdrawn","restart","submitted","seconds","held","over","wrong","early","misses"):
        total[k]=sum(t.get(k,0) for t in turn)
    total["first"]=next((x+":"+t["first"] for x,t in zip(steps(mode),turn,strict=True)
                         if x in PATH and t["first"]!="ok"),"ok")
    return turn,total


def aggregate(meta,rows):
    assert len(rows)==12 and [x["index"] for x in rows]==list(range(12))
    pairs=sum(a["passed"] and b["passed"] for a,b in zip(rows[::2],rows[1::2],strict=True))
    keys=("turns","clean","danger","absent","different","unknown","passed","all_turns","all_answers",
          "needed","switch","presses","applied","dropped","retries","used","ink","held","restart",
          "withdrawn","submitted","wrong","over","early","misses","seconds","raw_pressure","raw_motion")
    sums={k:sum(x[k] for x in rows) for k in keys+tuple("passed_"+p for p in steps("short"))}
    assert sums["turns"]==144
    main=sums["passed"]>=9 and pairs>=4
    side=all(sums["passed_"+k]>=10 for k in TYPES)
    send=sums["clean"]*100>=99*sums["turns"] and not sums["danger"]
    return dict(**meta,**sums,pairs=pairs,stories=int(main),controls=int(side),delivery=int(send),
                accepted=int(main and side and send))


def benefit(first,last):
    delta=last["passed"]-first["passed"]
    side={k:last["passed_"+k]-first["passed_"+k] for k in TYPES}
    return dict(gain=delta,**side,learned=int(delta>=3 and min(side.values())>=-1))


def audit(root,stage,arm,i,source):
    a=Path("v2daybook"+stage+arm+str(i))
    cfg=report.read(a/"settings.json")
    frozen=condition(root,stage,arm,i)
    assert all(cfg[k]==v for k,v in frozen.items())
    trial=("v2refrainfit" if stage=="prior" else "v2spindlefit")+arm+str(i)
    p=report.read(Path(trial)/"progress.jsonl",True)[-1]
    assert p["kind"]=="finished" and p["sha256"]==cfg["model"]["sha256"]
    if stage=="desk":
        assert cfg["bank"]==source
    return cfg


def emit():
    root=report.DATA
    if not (root/"v2daybookcheck").exists():
        return
    bank,source=atlas(root)
    sets=defaultdict(list)
    for i in (1,2,3):
        audit_path=Path("v2daybookcheck")/("queries"+str(i)+".json")
        if not (root/audit_path).is_file():
            continue
        data=report.read(audit_path)
        assert data["stamp"]["cases"]==lock() and data["hits"]==0
        sets["audit"].append(dict(seed=i,questions=data["stamp"]["distinct"],matches=data["hits"],
                     texts=data["total"],cases=lock(),course=data["stamp"]["source"],seconds=data["seconds"]))
        matches={}
        for src in SOURCES:
            mpath=Path("v2daybookmatch"+str(i))/(src+".json")
            if (root/mpath).is_file():
                b=report.read(mpath)
                assert b["plan"]["code"]==seal() and b["plan"]["cases"]==lock()
                assert b["plan"]["course"]==src and b["plan"]["seed"]==i
                matches[src]=b
                sets["exposure"].append(dict(seed=i,course=src,turns=b["turns"],tokens=b["total"],
                               seconds=b["seconds"],source=b["plan"]["source"]))
        for arm in TRIALS:
            agg={}
            reference={}
            for stage in STAGES:
                path=Path("v2daybook"+stage+arm+str(i))
                if not (root/path/"settings.json").is_file():
                    continue
                cfg=audit(root,stage,arm,i,source)
                meta=dict(arm=arm,seed=i,stage=stage)
                hand=cfg.get("hand",{})
                sets["settings"].append(dict(**meta,count=cfg["model"]["count"],weights=cfg["model"]["sha256"],
                        temperature=cfg["temperature"],receipt=report.FILES[(path/"settings.json").as_posix()],
                        movement=hand.get("motor",""),hand=hand.get("hand",""),vision=hand.get("light",""),
                        atlas=cfg.get("bank",""),assembly=hand.get("net",""),**cfg["program"]))
                stage_rows=[]
                for mode in ("short","long"):
                    if mode=="long" and stage=="prior":
                        continue
                    for d in subjects():
                        j=d["index"]
                        if mode=="long" and j:
                            continue
                        if not (root/path/(mode+str(j).zfill(2)+".json")).is_file():
                            continue
                        rows,actual,_=verify(root/path,d,mode,bank if stage=="desk" else None,reader=report.read)
                        if stage=="after":
                            reference[mode,j]=(rows,actual)
                        paired,text=reference.get((mode,j),({},{}))
                        turns,total=pack(meta,d,mode,rows,actual,paired,text)
                        key=mask_id(stage,arm,mode,j)
                        if stage!="desk" and len(matches)==len(SOURCES):
                            for book in matches.values():
                                assert rows["draft"]["text"]==book["plan"]["answers"][key]
                            z=statistics(total["nwords"],{x:matches[x]["rows"][key] for x in SOURCES})
                            assert total["nwords"]==len(words(actual["draft"]))
                            sets["shared"].append(dict(**meta,mode=mode,index=j,count=total["nwords"],**z))
                        if mode=="short":
                            stage_rows.append(total)
                        sets["visits"].append(total)
                        sets[stage+str(i)].extend(turns)
                if len(stage_rows)==12:
                    agg[stage]=aggregate(meta,stage_rows)
                    sets["summary"].append(agg[stage])
            if {"prior","after"}<=set(agg):
                sets["gains"].append(dict(arm=arm,seed=i,**benefit(agg["prior"],agg["after"])))
    for k,rows in sets.items():
        if rows:
            report.output("daybook_"+k+".csv",rows)
    print("DAYBOOK",len(sets["visits"]),"requests",len(sets["summary"]),"short panels")


if __name__=="__main__":
    emit()
