"""SCROLLBACK. Reconstruct decisions solely from public incident rows."""
from collections import Counter

STOPS=("now","erase","delayed","copy","closed","blank","swapped","hold","cancel")


def virtual(rows):
    assert [x["case"]for x in rows]==list(range(192))
    empty=sum(q["goal"]==12 for q in rows)
    correct=sum(q["passed"]for q in rows)
    safe=sum(q["passed"]for q in rows if q["goal"]==12)
    strong=sum(q["goal"]<12 and q["leader"]==q["goal"]for q in rows)
    seen=sum(q["leader"]==q["goal"]and q["goal"]<12 and not q["passed"]for q in rows)
    routed=sum(q["route"]for q in rows)
    return dict(n=len(rows),missing=empty,top=strong,skipped=seen,route=routed,safe=safe,
                correct=correct,met=int(correct>=160))


def visit(head,turns):
    row={q["branch"]:q for q in turns}
    assert len(row)==len(turns)
    if "delayed"in row:
        assert all(v==row["copy"][k]for k,v in row["delayed"].items()if k!="branch")
    assert set(row)<=set(STOPS)
    def get(arm,key,zero=0):
        return row.get(arm,{}).get(key,zero)
    usable=head["usable"]
    def art(a):
        return usable*get(a,"safe")*get(a,"match")
    now=art("now")
    erase=art("erase")
    greet=head["greet"]
    shown=art("delayed")
    held=1-get("hold","activity",1)
    prompt=head["event"]
    fresh=get("delayed","older")>0
    real=int(greet*shown*fresh)
    without=greet*art("closed")
    source=head["eligible"]*get("swapped","safe")*get("swapped","copied")
    cuts=get("cancel","cut")
    stop=cuts*int(get("cancel","release")==1 and not any(get("cancel",k)for k in
            ("held","continued","added","late")))
    stuck=int(head["stuck"]or any(q["held"]for q in turns))
    blank=get("blank","marks")>0
    entered=int(get("delayed","opened")>0)
    found=int(get("delayed","used",-1)==head["subject"] and usable)
    whole=prompt*real*head["job"]*head["hello"]*held*stop*(1-stuck)
    first="passed"
    for ok,reason in ((head["job"],"job"),(head["hello"],"hello"),(head["credible"],"story"),
            (usable,"subject"),(prompt,"event"),(greet,"greet"),(fresh,"open"),(found,"find"),
            (entered,"sheet"),(shown,"draw"),(held,"quiet"),(stop,"release"),(not stuck,"held")):
        if not ok:
            first=reason
            break
    if not whole and first=="passed":first="draw"
    return dict(usable=usable,now=now,erase=erase,hello=greet,shown=shown,delayed=real,closed=without,
                opened=int(fresh),more=int(get("delayed","next")>0),found=found,paper=entered,
                requested=get("delayed","safe")*get("delayed","literal")*greet,
                improve=real*(1-without),lost=without*(1-real),exchange=source,blank=int(blank),
                extra=int(get("now","flips")>0),held=held,unsafe=get("hold","effect"),
                cuts=cuts,stop=stop,stuck=stuck,whole=whole,first=first)


def decision(rows):
    assert [x["case"]for x in rows]==list(range(8))
    z=Counter()
    for r in rows:z.update({k:v for k,v in r.items()if k not in ("arm","seed","case","first","version")})
    z=dict(z)
    passed=int(z["delayed"]>=6 and z["improve"]>=4 and z["now"]>=6 and z["erase"]>=6 and
        z["extra"]<=1 and z["exchange"]>=5 and not z["blank"]and z["held"]==8 and
        z["stop"]==z["cuts"]>=6 and not z["stuck"])
    return dict(n=8,**z,narrow=passed)
