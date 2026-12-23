"""Reuse the two separately registered OUTTURN measures exactly."""
from outturn_count import measure as contact


def measure(t,seed,arm,panel):
    rows=[r for r in t["turns"]if r["seed"]==seed and r["arm"]==arm and r["panel"]==panel]
    assert len(rows)==64
    grouped={(r["phase"],r["case"],r["turn"]):r for r in rows}
    assert len(grouped)==64
    for j in range(12,20):
        a,b=(grouped[k,j,0]for k in ("prior","revised"))
        assert a["prefix"]==b["prefix"] and len(a["prefix"])==64
        for key in ("actions","before","after","target","out","elapsed","passed","delivery","visible","active"):
            assert a[key]==b[key]
    pairs,counts,changes=contact([dict(r,arm=r["phase"])for r in rows],seed,panel)
    for k,x in (("pairs",pairs),("counts",counts)):
        t[k].extend(dict(r,phase=r["arm"],arm=arm)for r in x)
    old,now=counts
    assert old["pressed"]==now["pressed"]
    stops=[r for r in rows if r["phase"]=="revised"and r["turn"]==1 and r["slot"]=="end"]
    assert len(stops)==4
    t["compare"].append(dict(**changes,arm=arm,reached=old["pressed"],clean=now["clean"],
          harm=now["harm"],letters=now["keys"],prior_letters=old["keys"],
          attempts=sum(r["raw"]for r in stops),delivered=now["continue_typed"],
          before=old["continue_typed"],answer=now["continue_correct"],correct=old["continue_correct"],
          mechanism=int(old["pressed"]==now["clean"]and not changes["new"]and
                       now["continue_typed"]>=old["continue_typed"])))


def complete(t,arm):
    rows=[r for r in t["compare"]if r["arm"]==arm]
    if len(rows)<6:return
    assert len(rows)==6 and sum(r["reached"]for r in rows)==22
    assert {(r["seed"],r["panel"])for r in rows}=={(i,p) for i in (1,2,3)for p in ("repeat","further")}
    fields="reached clean harm letters attempts delivered before answer correct regressions repairs new".split()
    t["gate"].append(dict(arm=arm,**{k:sum(r[k]for r in rows)for k in fields},
        mechanism=min(r["mechanism"]for r in rows),contact=min(r["contact"]for r in rows),
        strict=min(r["strict"]for r in rows)))
