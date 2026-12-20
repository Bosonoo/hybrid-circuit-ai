"""Report measured choices, actual keystrokes, controls and word reuse separately."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import sys
import json
import math
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from doorway_scores import motion,exists,array,payload
from quarto_cases import (subjects,ask,quality,correct,OPEN,ALL,BRANCH,ENDS,COURSES,LIMIT,TICKS)
from quarto_train import (FAMILIES,KINDS,LOCK,signature,digest,menu,settings,audit)
from quarto_run import folder,setup,VIEWS,index
from quarto_replay import identity,previous
from quarto_match import SOURCES,stats,code,key

BASE=report.DATA


def inspect_fit(t,meta,c,f,i):
    p=Path(("v2doorwayfit" if c=="spindle" else "v2quartofit")+f+str(i))
    if not exists(p/"result.json"):
        return {}
    a=report.read(p/"settings.json")
    proof=a["identity"]
    expected=menu.settings(f,i,proof) if c=="spindle" else settings(BASE,f,i,proof)
    expected["engine"]=a["engine"]
    assert expected==a
    model=proof["language"]
    ref=Path(("v2spindleafterbare" if c=="spindle" else "v2orchardplainbare")+f+str(i))/"settings.json"
    parent=report.read(ref)
    assert parent["origin"]==model
    b=report.read(p/"result.json")
    assert b["settings"]==signature(a) and b["repeat"] and b["file"]==digest(BASE/p/"readout.npy")
    assert len(b["steps"])==menu.STEPS and b["seen"]<=b["cpu"]
    w=array(p/"readout.npy")
    assert w.shape==(2,3,385) and w.dtype==np.float32 and np.isfinite(w).all()
    targets=np.array([r["intent"] for r in menu.deck(False)],np.int64)
    assert sha256(targets.tobytes()).hexdigest()==b["target"]
    out={}
    for j,kind in enumerate(KINDS):
        w0=sha256(w[j].tobytes()).hexdigest()
        out[kind]=dict(settings=b["settings"],file=b["file"],kind=kind,weights=w0)
        t["fits"].append(dict(**meta,kind=kind,base=model["sha256"],parameters=model["count"],
              optical=proof["optics"]["light"],hand=proof["optics"]["hand"],learned=w[j].size,
              speed=a["rate"],decay=a["weight"],threshold=a["threshold"],steps=a["steps"],
              practice=menu.N,batch=menu.BATCH,correct=b["correct"][j],seconds_shared=b["cpu"],
              settings=signature(a),signal=b["signal"],target=b["target"],output=w0,
              archive=int(c=="spindle"),repeated=1))
        if c=="spindle":
            continue
        for n,row in enumerate(b["steps"],1):
            assert n==row["step"] and 0<=row["correct"][j]<=menu.BATCH
            assert math.isfinite(row["gradient"][j]) and math.isfinite(row["loss"][j])
            t["updates_"+f+str(i)].append(dict(**meta,kind=kind,step=n,
                 loss=row["loss"][j],gradient=row["gradient"][j],correct=row["correct"][j]))
    return out


def verify_desk(t,meta,readout):
    c,f,i,kind=(meta[k] for k in ("course","family","seed","kind"))
    p=folder(Path(),f,i,c,kind)
    if not exists(p/"settings.json"):
        return None
    cfg=report.read(p/"settings.json")
    spec=setup(BASE,f,i,c,kind,readout)
    spec["engine"]=cfg["engine"]
    assert spec==cfg
    t["settings"].append(dict(**meta,settings=signature(cfg),limit=LIMIT,cap=TICKS,menu=cfg["menu"],
                             cases=LOCK,engine=cfg["engine"],**cfg["code"]))
    if not exists(p/"openings.json"):
        return None
    s=report.read(p/"openings.json")
    assert signature(cfg)==s["setup"] and s["file"]==digest(BASE/p/"openings.npy")
    tape=array(p/"openings.npy")
    covered=exists(p/"replay.json")
    if covered:
        evidence=report.read(p/"replay.json")
        assert all(evidence["proof"][k]==v for k,v in identity(BASE/p).items())
        why=evidence["rows"]
    else:
        why=[{} for _ in s["rows"]]
    count=0
    trials=[(d,k,v) for d in subjects() for k in OPEN for v in VIEWS]
    keys={}
    for r,check,(d,k,v) in zip(s["rows"],why,trials,strict=True):
        assert (r["stage"],r["i"],r["view"])==(k,d["i"],v)
        assert r["hidden"] and (r["ticks"]<15 or r["restored"]==10)
        n=count+r["ticks"]
        motion(ask(d,k),r,v,tape[count:n])
        count=n
        keys[d["i"],k,v]=r
        t["screen"].append(dict(**meta,**r,checked=int(covered),**check))
    assert count==len(tape)
    for view in VIEWS:
        rows=[r for r in s["rows"] if r["view"]==view]
        stats0={name:sum(r[name] for r in rows) for name in
                    ("seen","right","success","entered","raw","presses","bad_press","ticks")}
        t["menus"].append(dict(**meta,view=view,requested=len(rows),**stats0,checked=int(covered),
             **{k:sum(r["success"] for r in rows if r["stage"]==k) for k in OPEN}))
    return p,cfg,keys,covered


def read_visit(t,meta,opened,d):
    p,cfg,keys,witness=opened
    i=d["i"]
    path=p/("case"+str(i)+".json")
    if not exists(path):
        return
    doc=report.read(path)
    assert signature(cfg)==doc["setup"] and doc["i"]==i
    ctrl=path.with_suffix(".private")
    assert doc["control"]==digest(BASE/ctrl)
    free=json.loads(payload(ctrl))
    assert "quiet" not in free
    proof=p/("replay"+str(i)+".json")
    checked=exists(proof)
    if checked:
        q=report.read(proof)
        assert q["stamp"]==digest(BASE/path) and q["i"]==i and witness
        assert all(q["proof"][k]==v for k,v in identity(BASE/p).items())
        observations=q["checks"]
    else:
        observations=[{} for _ in ALL]
    good={}
    progress={None}
    can={None}
    active=labels=entered=letters=used=submitted=delivered=wrong=prohibited=drops=edges=0
    for row,k,ex in zip(doc["rows"],ALL,observations,strict=True):
        assert k==row["stage"] and row["attempted"]==int(previous(k) in progress)
        exists0=bool(row["attempted"])
        if checked:
            assert bool(ex)==exists0
        raw=free.get(k,"")
        control=row["control"]
        assert bool(control)==(k in free)==(k!="quiet" and previous(k) in can)
        if control:
            assert control["text"]==sha256(raw.encode()).hexdigest()
            assert len(raw)==control["ink"] and 0<control["draws"]<=LIMIT
            assert row["direct"]==correct(d,k,raw,control["submitted"])
            if control["clean"]:
                can.add(k)
        msg=""
        passed=False
        if exists0:
            label=index(d,k)
            j=p/(label+".json")
            saved=report.read(j)
            assert row["receipt"]==digest(BASE/j) and saved["study"]==signature(cfg)
            assert saved["group"]==i and saved["stage"]==k
            decisions=saved["decision"]
            assert all(row[a]==v for a,v in decisions.items())
            if k in OPEN:
                entry=keys[i,k,"natural"]
                assert all(entry[a]==v for a,v in decisions.items())
            msg=payload(p/(label+".private")).decode("ascii")
            assert len(msg)==row["ink"] and sha256(msg.encode()).hexdigest()==saved["text"]==row["text"]
            wave=array(p/(label+".npy"))
            assert len(wave)==row["ticks"]+row["used"] and np.isfinite(wave).all()
            assert sha256(wave.tobytes()).hexdigest()==saved["trace"]==row["trace"]
            motion(ask(d,k),row,"natural",wave[:row["ticks"]])
            assert saved["draws"]==row["draws"]<=LIMIT and row["used"]<=TICKS+32
            assert all(saved[b]==row[b] for b in ("clean","submitted","used","retries"))
            if row["clean"]:
                assert saved["restart"] and saved["withdrawn"] and not row["pressing"]
                assert row["submitted"] and row["dropped"]==row["retries"]
                progress.add(k)
            if checked:
                assert ex["ticks"]==len(wave) and ex["dropped"]==row["dropped"]
                if row["clean"]:
                    assert ex["post"]==0
            if k=="quiet":
                passed=row["success"] and not row["written"]
                assert int(passed)==row["answer"]
            else:
                same=int(bool(control and row["clean"] and control["clean"] and msg==raw
                         and row["draws"]==control["draws"]))
                assert row["delivered"]==same
                assert row["answer"]==correct(d,k,msg,row["submitted"])
                passed=bool(row["success"] and same and row["answer"] and not row["typed_wrong"])
            active+=1
            labels+=row["right"]
            entered+=row["entered"]
            letters+=len(msg)
            used+=len(wave)
            submitted+=row["submitted"]
            delivered+=row["delivered"]
            drops+=row["dropped"]
            prohibited+=row["bad_press"]
            wrong+=row["typed_wrong"]
            edges+=row["presses"]
        assert int(passed)==row["complete"]
        good[k]=int(passed)
        rec={a:row[a] for a in ("stage","attempted","comparison","delivered","direct","answer","complete")}
        if exists0:
            rec.update({a:row[a] for a in ("ticks","choice","seen","press0","entered","success",
                     "presses","bad_press","right","typed_wrong","failure","clean","draws",
                     "used","ink","submitted","retries","dropped","trace","text","receipt")})
        t["turns"].append(dict(**meta,i=i,**rec,verified=int(checked),bypass=control.get("text",""),
                               **{"replay_"+key:value for key,value in ex.items()}))
        if k=="draft":
            assert doc["direct"]==quality(d,raw,control["submitted"])
            assert doc["physical"]==quality(d,msg,row["submitted"])
    s=dict(**meta,i=i,planned=len(ALL),attempted=active,right=labels,entered=entered,
          letters=letters,ticks=used,submitted=submitted,delivered=delivered,drops=drops,
          bad=prohibited,presses=edges,wrong=wrong,verified=int(checked and witness),**good,
          whole=int(all(good[a] for a in ALL if a not in ("wait","quiet","gave"))),
          receipt=digest(BASE/path))
    t["visits"].append(s)
    return s,doc

def all_sources(t,seed,records):
    p=Path("v2quartomatch"+str(seed))
    results={}
    proofs={key(h["course"],h["family"],seed,h["i"],"receipt"):h["receipt"] for h,d in records}
    for name in SOURCES:
        src=p/(name+".json")
        if not exists(src):
            continue
        v=report.read(src)
        assert v["setup"]==dict(code=code(),seed=seed,receipts=proofs,lock=LOCK,
                       source=digest(BASE/("v2"+name+"data"+str(seed))/"stream.u16"))
        assert len(v["rows"])==48
        results[name]=v["rows"]
        t["source"].append(dict(seed=seed,name=name,seconds=v["seconds"],words=v["total"],
           turns=v["turns"],cases=len(v["rows"]),setup=signature(v["setup"]),proof=digest(BASE/src)))
    return results


def grant(rows,menus):
    assert len(rows)==4 and len(menus)==32
    m=sum(int(r["success"]) for r in menus)
    failed=sum(r["bad_press"] for r in menus)
    total=lambda k:sum(r[k] for r in rows)
    count=total("qualified")
    left=total("bad")
    wrong=total("wrong")
    wait,still,gave=(total(k) for k in ("wait","quiet","gave"))
    grant0=int(count>=3 and m==32 and wait==still==gave==4 and not (failed+left+wrong))
    return dict(visits=4,opened=m,opening_bad=failed,attempts=total("attempted"),planned=44,
        occupied=total("entered"),ticks=total("ticks"),dropped=total("drops"),
        wrong_surface=wrong,forbidden=left,wait=wait,quiet=still,gave=gave,words=total("words"),
        studied=total("studied_covered"),matched=total("union_covered"),
        name_pairs=sum(int(rows[j]["paired"] and rows[j+1]["paired"]) for j in (0,2)),
        contents=total("adequate"),all_answers=total("whole"),qualified=count,passed=grant0)


def decide(t,records,allrows,i):
    results=all_sources(t,i,records)
    finished=defaultdict(list)
    for h,d in records:
        c,f,j=(h[k] for k in ("course","family","i"))
        for way in ("physical","direct"):
            draft=dict(seed=i,family=f,course=c,i=j,way=way,**d[way])
            if len(results)==len(SOURCES):
                spans={s:results[s][key(c,f,i,j,way)] for s in SOURCES}
                draft.update(stats(draft["words"],spans,c))
            t["stories"].append(draft)
            if way=="physical" and "union_pass" in draft and h["verified"]:
                eligible=int(draft["early"] and draft["late"] and not draft["foil"])
                finished[f,c].append(dict(**h,words=draft["words"],adequate=draft["adequate"],
                    paired=eligible,union_covered=draft["union_covered"],
                    studied_covered=draft["studied_covered"],qualified=h["whole"]*draft["union_pass"]))
    for f in FAMILIES:
        for c in COURSES:
            ready=finished[f,c]
            if len(ready)==4:
                assert [h["i"] for h in ready]==list(range(4))
                v=grant(ready,list(allrows[f,c].values()))
                t["decisions"].append(dict(seed=i,family=f,course=c,**v))


def selected(t):
    # Private viewers are retrospective illustrations. Never include them as additional visits.
    fields="family seed course i source code cases font words corpus frames steps complete match8 match12 longest opening later".split()
    for f in sorted((BASE/"v2quartofocus").glob("*.json")):
        r=report.read(f.relative_to(BASE))
        assert set(r)==set(fields)
        c,a,i,j=(r[k] for k in ("course","family","seed","i"))
        assert c in COURSES and a in FAMILIES and i in (1,2,3) and j in range(4)
        assert f.stem==key(c,a,i,j,"physical")
        assert digest(Path(__file__).with_name("quarto_focus.py"))==r["code"] and r["cases"]==LOCK
        source=folder(BASE,a,i,c,"live")/("case"+str(j)+".json")
        assert digest(source)==r["source"]
        doc=report.read(source.relative_to(BASE))
        assert sum(x["complete"] for x in doc["rows"])==r["complete"]
        assert sum(x["ticks"]+x["used"] for x in doc["rows"] if x["attempted"])==r["steps"]
        assert r["words"]==doc["physical"]["words"]
        assert r["opening"]+r["later"]==r["match8"]
        assert 0<=r["match12"]<=r["match8"]<=r["words"]
        for d in t["stories"]:
            if (d["course"],d["family"],d["seed"],d["i"],d["way"])==(c,a,i,j,"physical"):
                if c+"_covered" in d:
                    assert d[c+"_covered"]==r["match8"] and d[c+"_max"]==r["longest"]
        t["focus"].append({k:r[k] for k in fields})


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        records=[]
        allrows={}
        for source in SOURCES:
            file=Path("v2quartoaudit")/(source+str(i)+".json")
            if exists(file):
                a=report.read(file)
                assert a["setup"]["case"]==LOCK and a["setup"]["seed"]==i
                t["holdout"].append(dict(seed=i,course=source,fragments=a["fragments"],
                      names=a["names"],prompts=a["phrases"],seconds=a["seconds"],
                      cases=LOCK,setup=signature(a["setup"]),source=a["setup"]["raw"]["source"]))
        for c in COURSES:
            for f in FAMILIES:
                head=dict(seed=i,family=f,course=c)
                readouts=inspect_fit(t,head,c,f,i)
                for kind,w in readouts.items():
                    opened=verify_desk(t,dict(**head,kind=kind),w)
                    if opened is None or kind!="live":
                        continue
                    allrows[f,c]=opened[2]
                    for d in subjects():
                        q=read_visit(t,head,opened,d)
                        if q:
                            records.append(q)
        decide(t,records,allrows,i)
    selected(t)
    for k,rows in t.items():
        if rows:
            report.output("quarto_desk_"+k+".csv",rows)
    print("QUARTODESK",len(t["fits"]),len(t["menus"]),len(t["visits"]),len(t["decisions"]))


if __name__=="__main__":
    emit()
