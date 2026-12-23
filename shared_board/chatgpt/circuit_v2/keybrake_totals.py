"""KEYBRAKE public replay. A release can leave an unwanted mark."""
from outturn_count import measure

ARMS=("original","fingers","notice","paired")
PANELS=("repeat","further","reverse")


def aggregate(t,i):
    def pick(rows,arm,p):
        return [x for x in t[rows]if x["seed"]==i and x["arm"]==arm and x["panel"]==p]
    for panel in PANELS:
        for arm in ARMS:
            turns=pick("turns",arm,panel)
            if not turns:continue
            assert len(turns)==32 and len(pick("runs",arm,panel))==1
            q={(r["case"],r["turn"]):r for r in turns}
            assert len(q)==32
            for j in range(12,16):
                x,y=q[j,0],q[j+4,0]
                assert x["peer"]==0 and y["peer"]==1
                for key in ("snapshot","after","actions","before","target","emission","held","activated"):
                    assert x[key]==y[key],key
                for k in (j,j+4):
                    first,notice=q[k,0],q[k,1]
                    assert first["held"]==first["activated"] and notice["edge"]in (0,1)
                    assert sum(z["elapsed"]for z in turns if z["case"]==k)>0
            # Use the established measure. Extract a single copy of the
            # current outcomes, independently of the comparison.
            a,b,_=measure([dict(z,arm=side)for side in ("prior","revised")for z in turns],i,panel)
            for z in a[:4]:
                good=z["clean"]*z["continue_correct"]*int(z["later"]==4)
                t["pairs"].append(dict(z,arm=arm,safe_and_right=good))
            t["counts"].append(dict(b[0],arm=arm))
            reference=pick("turns","original",panel)
            if arm=="original"or not reference:continue
            both=[dict(z,arm=side)for side,items in (("prior",reference),("revised",turns))for z in items]
            _,counts,d=measure(both,i,panel)
            contact=counts[1]
            # Keep unsolicited proposals separate even if vetoed. A
            # withdrawal motion on a held key is allowed by OUTTURN.
            t["comparison"].append(dict(arm=arm,**d,violations=contact["harm"],
                    proposed=contact["attempted"],later_effects=contact["later_harm"],
                    hurt_text=max(0,counts[0]["continue_correct"]-contact["continue_correct"])))
    for arm in ARMS[1:]:
        rows=[x for x in t["comparison"]if x["seed"]==i and x["arm"]==arm]
        if len(rows)!=3:continue
        assert {z["panel"]for z in rows}==set(PANELS)
        count=lambda k:sum(z[k]for z in rows)
        contact=int(count("contact")==3 and not count("violations")and not count("new"))
        strict=int(contact and count("strict")==3)
        t["decision"].append(dict(seed=i,arm=arm,repeated=12,starts=8,
              prior=count("previous"),after=count("now"),new_harm=count("new"),
              regressions=count("regressions"),contact=contact,strict=strict))


def validate_further(t,i):
    for a in ARMS:
        starts={(z["panel"],z["case"]):z for z in t["turns"]if z["seed"]==i and z["arm"]==a and z["turn"]==0}
        for j in range(12,20):
            if ("further",j)in starts and ("reverse",j)in starts:
                x,y=starts["further",j],starts["reverse",j]
                for k in ("snapshot","after","before","actions","target"):
                    assert x[k]==y[k]
