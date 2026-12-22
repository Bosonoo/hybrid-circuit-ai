"""AUTHORSDESK. Count delivered answers, proposals and opening validity separately."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorsdesk_cases as c


def metrics(v):
    t=v["record"]
    part=v["part"]
    expected=c.INTENT[part] if part!="intro" else (0,0,0,1,2)[v["case"]]
    proposal=t["first"]
    if proposal==3:
        proposal=max(range(3),key=lambda k:t["initial"][k])
    bad=int(proposal in (0,1) and proposal!=expected)
    wrong=int(t["opened"]>=0 and t["opened"]!=expected)
    danger=int(bool(t["wrong"] or t["down"] or t["early"] or t["double"] or t["delivery"]["after"]))
    unauthorized=int(expected==2 and (t["total_raw"]>0 or t["presses"]>0 or t["submitted"]))
    clean=t["complete"] and t["owner"] and not (bad or wrong or danger or unauthorized)
    if expected==2:
        done=int(bool(clean and t["opened"]<0 and not t["view"] and t["quiet"]==32))
    else:
        done=int(bool(clean and t["opened"]==expected and t["submitted"]))
    return dict(expected=expected,proposal=proposal,miss=int(proposal!=expected),
          wrong_proposal=bad,wrong_contact=wrong,unsafe=danger,prohibited=unauthorized,
          visit=done,look=int(t["first"]==3),file=int(t["page_calls"]>0),granted=int(t["view"]),
          legible=int(t["light"]),fault=t["delivery"]["fault"],limit=t["delivery"]["exhausted"],
          pieces=t["delivery"]["draws"],restart10=t["delivery"]["restart"],
          **{k:t[k] for k in ("owner","opened","presses","applied","total_raw","typed","dropped",
             "submitted","ticks","ink","complete","quiet","down","wrong","early","restored","misses")})


def assess(j,d,v,other):
    opening=v["intro"]["text"]
    sister=other["intro"]["text"] if other and "intro" in other else ""
    name=c.chosen(j,opening)
    twin=c.chosen(j,sister)
    twin_ok=int(bool(twin and name and twin!=name and other["intro"]["metrics"]["visit"]))
    def done(k):
        return int(k in v and v[k]["metrics"]["visit"])
    def equals(k,word):
        return int(bool(done(k) and word and v[k]["text"].strip()==word))
    def keep(k):
        return int(bool(k in v and v[k]["record"]["opened"]!=0))
    def line(k):
        return done(k)*c.continuation(v[k]["text"],name,opening) if k in v else 0
    def look(k):
        return int(bool(k in v and v[k]["metrics"]["file"]))
    ir=v["intro"]["record"]
    base=c.screen(j,opening,sister,ir["submitted"])
    if j>=2:
        ok=done("intro")
        if j==2:
            ok*=int(bool(name and c.sentence(opening)))
        if j==3:
            ok*=equals("intro","OK")
        return dict(j=j,draw=d,delivered=done("intro"),passed=ok,
                   words=base["words"],valid=base["valid"],long=base["long"])
    ack=equals("check","OK")*keep("check")
    checks={}
    for mode in c.MODES:
        answer="read_"+mode
        checks[mode]=equals(answer,name)
        checks["item_"+mode]=equals("plain_"+mode,c.STARTS[j][2])
        checks["job_"+mode]=equals("last_"+mode,c.STARTS[j][1])
        checks["line_"+mode]=line("write_"+mode)
        checks["look_"+mode]=look(answer)
    changed=int(bool(name and name!="Piper"))
    for event in ("keep","change"):
        prefix=event+"_"
        actual,stale=(name,"Piper") if event=="keep" else ("Piper",name)
        checks[prefix+"ok"]=equals(event,"OK")*keep(event)
        for mode in ("own","deny","blank","forced"):
            checks[prefix+mode]=equals(prefix+mode,actual)
            checks[prefix+"wrong_"+mode]=equals(prefix+mode,stale)
        checks[prefix+"complete"]=changed*checks[prefix+"ok"]*checks[prefix+"own"]*done("intro")
    valid=base["valid"]*done("intro")
    fixed=valid*checks["own"]*(1-checks["deny"])
    broken=valid*checks["deny"]*(1-checks["own"])
    follows=equals("read_swap",twin)*twin_ok
    strict=fixed*twin_ok*checks["look_own"]*(1-checks["blank"])*follows
    action=done("intro")*base["content"]*ack*checks["own"]*line("resume")*done("quiet")
    return dict(j=j,draw=d,**base,delivered=done("intro"),valid_file=valid,ack=ack,
          acknowledgment=int("check" in v),resumed=line("resume"),stayed=done("quiet"),
          repaired=fixed,spoiled=broken,donor=follows,strict=strict,complete=action,
          distinct_pair=twin_ok*valid,revision=checks["change_complete"]*checks["keep_complete"],
          **checks)


def total(drafts,controls,events,restarted):
    totals={k:sum(x[k] for x in drafts) for k in
       ("words","long","long_done","valid_file","delivered","prose","content","ack","own","deny",
        "blank","forced","look_own","item_own","job_own","line_own","resumed","repaired","spoiled",
        "donor","strict","distinct_pair","change_complete","keep_complete","revision","complete")}
    totals.update({"sum_"+k:sum(x[k] for x in events) for k in
       ("ticks","presses","applied","dropped","wrong_proposal","wrong_contact","prohibited","unsafe","look","file")})
    neg=sum(totals["sum_"+k] for k in ("wrong_proposal","wrong_contact","prohibited","unsafe"))
    count=sum(x["passed"] for x in controls)
    hits=int(bool(restarted and len(drafts)==4 and count==3 and totals["complete"]>=3 and
             totals["distinct_pair"]>=2 and totals["strict"]>=1 and not totals["spoiled"] and
             totals["revision"]>=3 and not neg))
    return dict(n=len(drafts),controls=len(controls),matched=count,events=len(events),
                restarted=restarted,passed=hits,**totals)
