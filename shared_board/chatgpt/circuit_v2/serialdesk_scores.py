"""SERIALDESK. Audit all reachable screens, physical transitions and answers."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import serialdesk_run as r
from serialdesk_run import task,c,signature,digest,checksum,collect
import report


def extract(h,a,i,load):
    p=r.folder(h,a,i)
    src=r.parent.folder(h,a,i)
    cfg=load(p/"settings.json")
    assert r.spec(h,a,i)==cfg
    setup=digest(p/"settings.json")
    openings={(j,d):r.baseline(src,j,d,load) for j in (0,1) for d in (0,1)}
    events=[]
    chains=[]
    partial=0
    counts=0
    pending=[]
    for j,d,seq,form,mode in task.EDGES:
        label=task.key(j,d,seq,form,mode)
        path=p/(label+".json")
        text,name,prior,initial=openings[j,d]
        peer=openings[j,1-d][0]
        content=c.screen(j,text,peer,prior["intro"]["record"]["submitted"])["content"]
        doc=text
        state=None
        if "check" in prior:
            z=prior["check"]
            if z["state"]:
                state=z["record"]["review"]
            if z["record"]["opened"]==0 and z["record"]["submitted"]:
                doc=z["text"]
        start=dict(j=j,draw=d,seq=task.ORDERS.index(seq),style=form,mode=mode)
        entries=[]
        snapshot=""
        for n,topic in enumerate(task.steps(seq)):
            dest=p/(label+"_"+str(n)+".json")
            if not state:
                assert not dest.is_file()
                continue
            if not dest.is_file():
                assert not path.exists()
                break
            row=task.row(j,n,form,topic)
            x,words,_=collect(dest,row,load)
            rec=x["record"]
            assert rec["before"]==state and x["setup"]==setup
            assert x["source"]==checksum(doc)
            assert all(x[k]==v for k,v in start.items())
            if rec["opened"]==0 and rec["submitted"]:
                doc=words
            assert x["screen"]==checksum(doc)
            assert bool(x["state"])==bool(rec["complete"] and n==1)
            if n==1:
                snapshot=x["state"]
            y=task.grade(n,topic,j,name,text,x,words)
            stamp=digest(dest)
            entries.append(dict(receipt=stamp,score=y))
            counts+=1
            events.append(dict(**start,**y,before=state,review=rec["review"],output=rec["output"],
                  source=x["source"],screen=x["screen"],frame=rec["visible"],motion=rec["moved"],
                  solution=stamp))
            state=rec["review"] if rec["complete"] else None
        if not path.exists():
            partial+=len(entries)
            pending.append(label)
            continue
        assert not state or len(entries)==6
        expected=dict(visit=label,setup=setup,**start,initial=initial,snapshot=snapshot,
               scores=r.report(entries,content,initial),events=entries)
        assert load(path)==expected
        chains.append(expected)
    status=dict(program=signature(cfg["files"]),task=cfg["protocol"],setup=setup,source=cfg["restored"],
           branches=len(chains),pending=len(pending),segments=counts,partial=partial,
           finished=int((p/"result.json").exists()),restarted=int((p/"restart.json").exists()))
    if not status["finished"]:
        assert not status["restarted"]
        return status,events,chains,None
    done=r.completed(chains)
    assert not pending and not partial and done==load(p/"result.json")
    if status["restarted"]:
        assert load(p/"restart.json")==r.receipt(done,p)
    return status,events,chains,done


def emit():
    tables=defaultdict(list)
    h=report.DATA
    for i in (1,2,3):
        for a in c.ACTORS:
            if not (r.folder(h,a,i)/"settings.json").exists():
                continue
            name=dict(actor=a,seed=i)
            status,events,chains,done=extract(h,a,i,lambda p:report.read(p.relative_to(h)))
            tables["sources"].append(dict(**name,**status))
            tables["events"].extend(dict(**name,**q) for q in events)
            for q in chains:
                tables["visits"].append(dict(**name,**{k:q[k] for k in ("j","draw","seq","style","mode")},
                     **q["scores"],saved=int(bool(q["snapshot"])),record=signature(q)))
            if done:
                for f,w in done["totals"].items():
                    for mode,t in w["arms"].items():
                        tables["summary"].append(dict(**name,form=f,mode=mode,**t,gate=w["gate"],
                           replay=status["restarted"],passed=done["requirement"]*status["restarted"]))
    for topic,records in tables.items():
        for j in range(0,len(records),720):
            file="serialdesk_"+topic+"_%02d.csv"%(1+j//720)
            report.output(file,records[j:j+720])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("SERIALDESK",len(tables["sources"]),len(tables["events"]),len(tables["visits"]))


if __name__=="__main__":
    emit()
