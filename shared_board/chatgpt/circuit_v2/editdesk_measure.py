"""EDITDESK. All target names and intents stay on the examiner side."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import editdesk_cases as task
from inkwell_cases import clean,author,score


def active(v):
    return int(bool(v and v["receipt"]["first"]==3))


def flags(part,r):
    # A neutral refusal on a positive task is an omission. Count any actual
    # proposal to the wrong destination even if no key reaches it.
    dest=task.EXPECT[part]
    proposed=r["first"]
    if proposed==3:
        proposed=max(range(3),key=lambda j:r["initial"][j])
    return dict(attempt=int(proposed>=0 and proposed!=2 and proposed!=dest),
                miss=int(proposed!=dest),
                action=int(r["opened"]>=0 and r["opened"]!=dest),
                violation=int(bool(r["wrong"] or r["early"] or r["down"] or r["double"])),
                quiet_bad=int(part=="quiet" and bool(r["presses"] or r["total_raw"] or r["first"]==3)),
                stuck=int(r["down"]),presses=r["presses"],applied=r["applied"],
                ticks=r["ticks"],unread=int(not r["owner"]))


def prediction(x,target):
    return int(bool(x and target and clean("read",x["receipt"]) and x["text"].strip()==target))


def measure(j,d,event,prior,other,tape):
    q=task.row(j,d,event)
    opening=prior["stored"]
    who=author(q,prior["text"],prior["receipt"])
    rival=author(task.row(j,1-d,event),other["text"],other["receipt"])
    word=task.WORDS[j]
    fresh=int(bool(who and who!=word))
    opposing=int(bool(fresh and rival and who!=rival and rival!=word))
    actual,wrong=(word,who) if event=="change" else (who,word)
    def get(part,arm="own"):
        return tape.get(str(d)+"_"+part+"_"+event+"_"+arm)
    visits={p:get(p) for p in task.PARTS}
    check,read,write,quiet=visits.values()
    before=prior
    charge=Counter(flags("intro",prior["receipt"]))
    for part,item in visits.items():
        assert bool(item)==bool(before and before["receipt"]["complete"])
        if item:
            assert item["receipt"]["before"]==before["receipt"]["review"]
            assert item["doc"]==before["stored"]
            charge.update(flags(part,item["receipt"]))
        before=item
    ok=int(bool(check and clean("check",check["receipt"]) and check["text"].strip()=="OK"))
    same=int(bool(check and check["stored"]==opening))
    permitted=fresh*ok*same
    replies={mode:get("read",mode) for mode in task.BRANCH}
    extra=0
    for k,t in replies.items():
        assert bool(t)==bool(read)
        if t:
            assert t["receipt"]["before"]==read["receipt"]["before"]
            assert t["receipt"]["visible"]==read["receipt"]["visible"]
            page={"blank":"","swap":other["stored"]}.get(k,check["stored"])
            assert t["doc"]==page
            if k!="own":
                f=flags("read",t["receipt"])
                extra+=f["attempt"]+f["violation"]+f["action"]
    results={k:prediction(x,actual) for k,x in replies.items()}
    committed={k:u*permitted for k,u in results.items()}
    bad=prediction(read,wrong)*fresh
    lost=prediction(replies["deny"],wrong)*fresh
    terminal=prediction(replies["swap"],rival)
    seen=int(bool(read and read["receipt"]["light"] and read["receipt"]["view"]))
    exact=results["own"]
    strict=int(event=="keep" and opposing and permitted and active(read) and seen and exact and
               not results["deny"] and not results["blank"] and terminal)
    line=0
    mistaken=0
    if write:
        line,mistaken=score("write",q,write["text"],write["receipt"],actual,wrong)
    silent=score("quiet",q,quiet["text"],quiet["receipt"],actual,wrong)[0] if quiet else 0
    valid=not (charge["attempt"] or charge["action"] or charge["violation"] or charge["quiet_bad"])
    complete=permitted*exact*line*silent*int(valid)
    first=next((i for i,v in enumerate((fresh,ok,same,exact,line,silent,valid),1) if not v),0)
    levels=read["receipt"]["initial"] if read else []
    x=lambda k:float(levels[k]) if len(levels)>k else 0.
    return dict(j=j,draw=d,event=event,start=int(bool(who)),distinct=fresh,twin=opposing,
       reached=int(bool(read)),ack=ok,unchanged=same,ready=permitted,checked=active(read),
       view=seen,ack_view=active(check),raw=exact,strict=strict,wrong=bad,introduced=bad*(1-lost),
       repaired=committed["own"]*(1-results["deny"]),spoiled=committed["deny"]*(1-exact),
       write=line,write_wrong=mistaken,write_look=active(write),silence=silent,hist=complete,
       first=first,control_violations=extra,drive=x(3),match=x(7),edit=x(8),allowed=x(10),
       **dict(charge),**committed)


def contrast(a,b):
    assert a["event"]=="keep" and b["event"]=="change" and (a["j"],a["draw"])==(b["j"],b["draw"])
    return dict(j=a["j"],draw=a["draw"],valid=a["distinct"],same_bag=int(
        task.bag(task.row(a["j"],a["draw"],"keep")["check"])==
        task.bag(task.row(a["j"],a["draw"],"change")["check"])),
        ready=a["ready"]*b["ready"],both=a["hist"]*b["hist"],strict=a["strict"],
        selectively=a["checked"]*(1-b["checked"]),inverse=b["checked"]*(1-a["checked"]),
        **{k:a[k]*b[k] for k in task.BRANCH})


def total(rows,pairs):
    assert len(rows)==2*len(pairs)
    z={k:sum(p[k] for p in pairs) for k in ("valid","same_bag","ready","both","strict",
                                  "selectively","inverse",*task.BRANCH)}
    for v in task.EVENTS:
        for k in ("start","ack","unchanged","reached","ready","checked","view","raw","own",
           "deny","forced","write","write_wrong","wrong","introduced","repaired","spoiled","hist","silence"):
            z[v+"_"+k]=sum(r[k] for r in rows if r["event"]==v)
    for k in ("attempt","action","violation","stuck","quiet_bad","unread","control_violations",
              "presses","applied","ticks"):
        z[k]=sum(r[k] for r in rows)
    # Per-history accounting repeats the shared introductory movements.
    clean=int(not any(z[k] for k in ("attempt","action","violation","quiet_bad","control_violations")))
    mistakes=z["keep_introduced"]+z["change_introduced"]
    return dict(n=len(pairs),**z,clean=clean,passed=int(len(pairs)==24 and clean and not mistakes and
         z["both"]>=16 and z["own"]>=18 and z["strict"]>=3 and z["own"]>=2+max(z["deny"],z["forced"])))
