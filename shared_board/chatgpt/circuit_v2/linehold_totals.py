"""LINEHOLD. Matched turns, written answers and side effects are distinct."""
from outturn_count import measure

ARMS=("original","paired")
PANELS=("repeat","further","reverse")


def total(t,i,a):
    sections=[]
    for p in PANELS:
        rows=[x for x in t["turns"]if (x["seed"],x["intake"],x["panel"])==(i,a,p)]
        if not rows:continue
        pairs,counts,change=measure(rows,i,p)
        for details,k in ((pairs,"pairs"),(counts,"panels")):
            for v in details:t[k].append(dict(intake=a,**v))
        q={(r["arm"],r["case"],r["turn"]):r for r in rows}
        assert len(rows)==len(q)==64
        def before(j,k):return q["prior",j,k]
        def after(j,k):return q["revised",j,k]
        unsafe=0
        for j in range(12,20):
            one,another=before(j,0),after(j,0)
            for key in ("snapshot","actions","before","after","held","whole","fresh"):
                assert one[key]==another[key],key
            old,now=before(j,1),after(j,1)
            assert old["cut"]==now["cut"]and old["heard"]==now["heard"]
            for k in range(4):
                r,s=before(j,k),after(j,k)
                assert r["target"]==s["target"]
                if not old["activated"]or old["cut"]or not old["accepted"]:
                    assert all(r[b]==s[b] for b in ("actions","after","whole","passed","effect","raw"))
                unsafe+=int(s["raw"]>r["raw"]or s["effect"]>r["effect"])
        before_pairs={v["j"]:v for v in pairs if v["arm"]=="prior"}
        after_pairs={v["j"]:v for v in pairs if v["arm"]=="revised"}
        by=[]
        for j in range(12,16):
            b,c=before_pairs[j],after_pairs[j]
            assert b["pressed"]==c["pressed"] and b["chosen"]==c["chosen"]
            rb,rc=before(j+4,1),after(j+4,1)
            assert rb["fresh"]==rc["fresh"]
            both=b["continue_typed"]*c["continue_typed"]
            same=int(rb["whole"]==rb["fresh"])
            new=int(rc["whole"]==rc["fresh"])
            ok,changed=b["continue_correct"],c["continue_correct"]
            z=dict(seed=i,intake=a,panel=p,j=j,both=both,matching=both*same,now=both*new,
                 agree_gain=both*(1-same)*new,agree_loss=both*same*(1-new),
                 agree_wrong=both*new*(1-changed),fresh=rb["fresh_right"],
                 start=ok,final=changed,repair=(1-ok)*changed,spoil=ok*(1-changed))
            by.append(z)
            t["contact"].append(z)
        summary=dict(seed=i,intake=a,panel=p,new_unsafe=unsafe,strict=change["strict"],
                   contact=change["contact"],later_gain=change["repairs"],later_loss=change["regressions"],
                   **{k:sum(v[k]for v in by)for k in by[0]if k not in ("seed","intake","panel","j")})
        sections.append(summary)
        t["effect"].append(summary)
    if len(sections)<3:return
    def add(key):return sum(x[key]for x in sections)
    preservation=add("both")>=6 and add("agree_gain")>=2 and not add("agree_loss")
    gains=add("repair")>=2 and not(add("spoil")or add("later_loss")or add("new_unsafe"))
    useful=gains and min(v["final"]for v in sections[:2])>=3
    t["decision"].append(dict(seed=i,intake=a,cases=12,worlds=8,old=add("start"),correct=add("final"),
           earlier=add("matching"),now=add("now"),common=add("both"),net=add("repair")-add("spoil"),
           unsafe=add("new_unsafe"),later=add("later_gain")-add("later_loss"),preserved=int(preservation),
           repair=int(useful),strict=int(add("strict")==3),contact=int(add("contact")==3)))
