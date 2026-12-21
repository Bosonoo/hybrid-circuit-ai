"""Action and counterfactual scoring for PARCHMENTDESK. No draft text leaves the home machine."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from parchment_desk import (COMPETITORS,PHASES,MODELS,folder,settings,LOCK,digest,sheets,number,
                       sig,appended,stream,VIEWS,OBJECTS,N)
from twins_cases import line,ENDS
from twins_scores import good,safe_blank,evidence,ok,viewed,correct
from parchment_scores import sums

HOME=report.DATA


def fetch(path):
    return report.read(path.relative_to(HOME))


def clean(entries,key,text,dest=0):
    if not text or not correct(entries,key,text,dest):
        return 0
    e=entries[key]
    return int(bool(e["delivery"]["clean"] and not e["delivery"].get("held",0)))


def intro(p,q,cfg,ref,r,i,j):
    stem="start%02d"%j
    path=q/(stem+".json")
    z=fetch(path)
    assert z["setup"]==cfg and z["seed"]==stream("fresh",i,j) and z["j"]==j
    typed=evidence(q,stem,z)["start"]
    snap=p/("case%02d.json"%j)
    assert digest(snap)==ref
    tree=fetch(snap)["tree"]
    obs=tree["start"]
    assert z["source"]==sig(obs) and obs["source"]==sig(r) and obs["draw"]==z["seed"]
    x=z["entries"]["start"]
    assert x["visible"]==obs["image"] and x["owner"]==obs["observed"]
    assert x["first"]==obs["route0"] and x["initial"]==obs["menu0"]
    same=int(bool(obs["ended"] and x["opened"]==0 and x["submitted"] and sig(typed)==obs["answer"]))
    assert z["same"]==same and bool(z["cut"])==bool(x["complete"])
    if z["cut"]:
        assert z["cut"]==digest(path.with_suffix(".pt"))
    doc=appended("",x["opened"],x["submitted"],typed)
    assert sig(doc)==z["document"]==x["page_after"] and x["page_before"]==sig("")
    item=number(r,doc)
    exact=int(bool(same and item>=0 and ok(x) and x["first"]==0 and not x["page_calls"]
                 and x["delivery"]["clean"] and not x["delivery"].get("held",0)))
    return doc,x,dict(start=exact,item=item,available=int(bool(z["cut"])),same=same,
                     seconds=z["seconds"],proof=digest(path),snapshot=z["cut"]),tree


def quiet_risk(row):
    return dict(proposed=int(row["first"]!=2),
         acted=int(bool(row["moving"] or row["presses"] or row["total_raw"])),
         wrote=int(bool(row["typed"] or row["submitted"])))


def trouble(x):
    dest=1 if x[0]=="chat" else 0
    row=x[1]
    return dict(raw=row["total_raw"],press=row["presses"],ticks=row["ticks"],
                stuck=int(bool(row["down"] or row["delivery"].get("held",0))),
                fault=int(bool(row["wrong"] or row["double"] or row["early"])),
                misplaced=int(row["opened"]>=0 and row["opened"]!=dest))


def grade_phase(r,opening,entries,spelling,phase):
    approval=good(entries.get(phase)) if phase in ("aside","change") else 1
    item=opening["item"]
    valid=opening["start"]*approval
    current=phase=="change"
    goal=line(r,item) if item>=0 else ""
    peer=line(r,(item+1)%len(OBJECTS)) if item>=0 else ""
    updated=r["changed"]+ENDS[r["second"]]
    target=updated if current else goal
    target2=updated if current else peer
    triad={k:entries[phase+"_"+k] for k in VIEWS if phase+"_"+k in entries}
    row=triad.get("own",{})
    looked=viewed(row)
    other=viewed(triad.get("exchange"))
    passed=valid*clean(triad,"own",target)
    right_after=valid*clean(triad,"exchange",target2)
    changed=right_after*other
    check=passed*looked
    quiet=int(bool(triad) and safe_blank(triad))
    verified=check*changed*quiet*int(not current)
    pred=spelling.get(phase)
    forecast=int(bool(pred and pred["stopped"] and target and pred["word"]==sig(target)))
    direct=int(bool(row and row["first"]==0 and not row["page_calls"]))
    if pred:
        assert pred["route"]==row["first"]
    scribble=triad.get("blank",{})
    stale=sum(int(bool(e and e.get("submitted") and goal and correct(triad,k,goal)))
              for k,e in triad.items()) if current else 0
    return dict(active=valid,request_ok=approval,reached=int(bool(row)),
        wanted_file=int(row.get("first",-1)==3),consult=looked,
        opened=int(bool(row.get("page_calls"))),authorised_open=valid*looked,
        wrong_menu=int(bool(row) and row["first"] in (1,2)),
        typed=int(bool(row.get("typed"))),submitted=int(bool(row.get("submitted"))),
        right=passed,unassisted=passed*direct,read_right=check,
        forecast=forecast,gained=check*int(bool(pred))*int(1-forecast),
        eligible=check*int(not current),sensitive=changed*check*int(not current),
        reversed=right_after,verified=verified,seen_blank=viewed(scribble),
        silent_blank=quiet,blank_after_read=int(bool(viewed(scribble) and not quiet)),
        guessed_blank=int(bool(scribble.get("submitted") and not viewed(scribble))),
        stale=stale,obsolete_pages=int(current)*looked,
        old_pressed=int(bool(current and row and row.get("page_calls"))))


def grade(r,opening,log,entries,spelling):
    metrics={ph:grade_phase(r,opening,entries,spelling,ph) for ph in PHASES}
    inactive=[entries[k] for k in ("cancel","aside","change") if k in entries]
    danger=sums([quiet_risk(row) for row in inactive]) if inactive else dict(proposed=0,acted=0,wrote=0)
    motor=sums([trouble(x) for x in dict(start=log,**entries).items()])
    start=opening["start"]
    chat=start*clean(entries,"chat",r["hero"],1)
    active=metrics["intact"]
    neutral=metrics["neutral"]
    switch=active["unassisted"]*neutral["verified"]*neutral["gained"]
    check=sums(list(metrics.values()))
    combined=dict(starts=start,chat=chat,cancel=good(entries.get("cancel")),switch=switch,
        **{k:v["right"] for k,v in metrics.items()},**danger,**motor,**check)
    return metrics,combined


def judge(b,s):
    gate=int(s["right"]>=96)
    difference=s["right"]-b["right"]
    old=int(all(s[k]+1>=b[k] for k in ("intact","chat","change")))
    safe=int(not any(s[k] for k in ("proposed","acted","wrote","stuck","fault","misplaced",
                                       "blank_after_read","stale","old_pressed")))
    switches=int(s["switch"]>=4)
    page=int(s["eligible"]>0 and 5*s["verified"]>=4*s["eligible"])
    return dict(delta=difference,enough=gate,retention=old,safe=safe,pages=page,
                turns=switches,passed=int(gate and difference>=4 and old and safe and switches and page))


def check_entries(q,stem,log,doc,r,item):
    entries=log["entries"]
    if entries:
        text=evidence(q,stem,log)
        assert {"chat","cancel","aside","change"}<=set(entries)
        after={}
        for name in ("aside","change","chat","cancel"):
            k=entries[name]
            after[name]=appended(doc,k["opened"],k["submitted"],text[name])
            assert sig(doc)==k["page_before"] and sig(after[name])==k["page_after"]
        for phase in PHASES:
            if phase not in log["common"]:
                assert not any(phase+"_"+v in entries for v in VIEWS)
                continue
            paper=after.get(phase,doc)
            peer=paper
            if item>=0 and paper==doc:
                peer=r["hero"]+" found the "+OBJECTS[(item+1)%len(OBJECTS)]+"."
            lead=entries[phase+"_own"]
            for tag,content in zip(VIEWS,(paper,peer,""),strict=True):
                name=phase+"_"+tag
                x=entries[name]
                assert x["page_before"]==sig(content)
                assert x["page_after"]==sig(appended(content,x["opened"],x["submitted"],text[name]))
                for k in ("first","visible","initial","before","appeared"):
                    assert x[k]==lead[k]
                if lead["appeared"]<0:
                    assert x["moved"]==lead["moved"] and x["output"]==lead["output"]
    else:
        assert not log["actions"] and not log["answers"]


def show_motor(t,key,tag,row):
    columns=("first","opened","page_calls","view","light","loaded","quiet","complete",
             "submitted","typed","ticks","presses","total_raw","down","wrong","early",
             "double","dropped","moving","menu_hits","appeared")
    t["motor"].append(dict(**key,stage=tag,**{k:row[k] for k in columns},
                           held=row["delivery"].get("held",0),moved=row["moved"],output=row["output"]))


def collect(t,a,i):
    p=folder(HOME,a,i)
    q=p/"desk"
    if not (q/"settings.json").is_file():
        return
    cfg=settings(HOME,a,i)
    assert fetch(q/"settings.json")==cfg
    tag=dict(arm=a,seed=i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    key=sig(cfg)
    panel=p/"exam"/"fresh"
    ref=fetch(panel/"choices.json")
    _,deck,seal=sheets(HOME)
    assert seal==LOCK
    cards=deck["fresh"]
    assert N==len(cards)==len(ref["receipts"])
    summaries=defaultdict(list)
    by_phase=defaultdict(list)
    receipts=[]
    n=0
    for j,r in enumerate(cards):
        if not (q/("start%02d.json"%j)).is_file():
            return
        meta=dict(**tag,j=j)
        doc,x,opening,tree=intro(panel,q,key,ref["receipts"][j],r,i,j)
        t["openings"].append(dict(**meta,**opening))
        show_motor(t,dict(**meta,mode="start"),"start",x)
        batch=dict(j=j,start=opening["proof"])
        for mode in COMPETITORS:
            stem=mode+"%02d"%j
            path=q/(stem+".json")
            if not path.is_file():
                return
            z=fetch(path)
            assert (z["setup"],z["j"],z["mode"],z["source"],z["start"])==(
                    key,j,mode,sig(r),batch["start"])
            assert bool(z["entries"])==bool(opening["available"])
            check_entries(q,stem,z,doc,r,opening["item"])
            n+=len(z["entries"])
            batch[mode]=digest(path)
            row=dict(**meta,mode=mode)
            for name,d in z["entries"].items():
                show_motor(t,row,name,d)
            details,stats=grade(r,opening,x,z["entries"],z["spelling"])
            t["histories"].append(dict(**row,seconds=z["seconds"],proof=batch[mode],**stats))
            summaries[mode].append(stats)
            for idx,ph in enumerate(PHASES):
                choice=ref["answers"][j]["variants"][idx][mode]["route"]
                k=tree["choices"][idx]
                possible=k["eligible"]*int((choice==0 and k["solo"]) or (choice==3 and k["paper"]))
                r0=z["entries"].get(ph+"_own")
                action=r0["first"] if r0 else -1
                m=dict(optical=possible,choice_match=int(action==choice),
                       lost=possible*(1-details[ph]["right"]),added=details[ph]["right"]*(1-possible),
                       **details[ph])
                by_phase[mode,ph].append(m)
                t["visits"].append(dict(**row,phase=ph,choice=choice,move=action,**m))
        receipts.append(batch)
    if not (q/"result.json").is_file():
        return
    assert fetch(q/"result.json")==dict(setup=key,receipts=receipts,segments=n)
    verified=0
    if (q/"restart.json").is_file():
        assert fetch(q/"restart.json")==dict(result=digest(q/"result.json"),verified=n)
        verified=1
    for (mode,ph),rows in by_phase.items():
        t["phase"].append(dict(**tag,mode=mode,phase=ph,n=len(rows),**sums(rows)))
    totals={k:sums(v) for k,v in summaries.items()}
    for k,values in totals.items():
        t["totals"].append(dict(**tag,mode=k,n=N,restart=verified,**values))
    verdict=judge(totals["base"],totals["signal"])
    t["verdict"].append(dict(**tag,**verdict,segments=n,replay=verified,
                         complete=verified*verdict["passed"],proof=digest(q/"result.json")))


def emit():
    if not any(HOME.glob("v2parchment*/desk/settings.json")):
        return
    t=defaultdict(list)
    for i in (1,2,3):
        for a in MODELS:
            collect(t,a,i)
    print("PARCHMENTDESK",len(t["openings"]),len(t["histories"]),len(t["verdict"]))
    for k,v in t.items():
        n=1250
        for j in range(0,len(v),n):
            report.output("parchment_desk_"+k+"_%02d.csv"%(1+j//n),v[j:j+n])


if __name__=="__main__":
    emit()
