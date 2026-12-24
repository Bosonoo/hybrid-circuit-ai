"""POSTSEAM. Recount earned deliveries separately from hypothetical proposals."""
SOURCES=("natural","hold","full","clean","wrong","target")
GATES=("normal","silent","force")


def recount(t,i):
    selected=lambda name:[z for z in t[name]if z["seed"]==i]
    rows={(z["panel"],z["j"]):z for z in selected("history")}
    arms=selected("answers")
    assert len(rows)in (4,8)
    keys={k for k,v in rows.items()if v["available"]}
    assert len(arms)==18*len(keys)
    choose={}
    for z in arms:
        k=z["panel"],z["j"]
        assert k in keys and z["source"]in SOURCES and z["arm"]in GATES
        idx=k,z["source"],z["arm"]
        assert idx not in choose
        choose[idx]=z
        assert 0<=z["right"]+z["mistake"]<=z["end"]<=1
        assert 1<=z["rank"]<=4096 and 1<=z["length"]<=192
        assert all(0<=float(z[p])<=1 for p in ("top","true_mass","wrong_mass","start_prob","end_prob"))
    actual={}
    for k in sorted(keys):
        ref=choose[k,"natural","normal"]
        actual[k]=ref["right"]
        assert rows[k]["contact"]==ref["word"] and rows[k]["proposed"]<=ref["length"]
        if rows[k]["proposed"]==ref["length"]:assert rows[k]["sampled"]==ref["out"]
        assert len({choose[k,s,"silent"]["out"]for s in SOURCES})==1
        for a in GATES:assert choose[k,"target",a]["word"]==rows[k]["gold"]
    index={}
    for src in SOURCES:
        for g in GATES:
            now={k:choose[k,src,g]for k in keys}
            right=sum(z["right"]for z in now.values())
            repairs=sum(z["right"]>actual[k]for k,z in now.items())
            spoils=sum(z["right"]<actual[k]for k,z in now.items())
            assert right==sum(actual.values())+repairs-spoils
            index[src,g]=right
            t["totals"].append(dict(seed=i,source=src,arm=g,cases=len(rows),n=len(keys),
                picked=sum(z["word"]==rows[k]["gold"]for k,z in now.items()),right=right,
                repairs=repairs,spoils=spoils,**{p:sum(z[p]for z in now.values())for p in (
                "first","end","blocked","stopped","mistake")}))
    x=index["natural","normal"]
    y=index["natural","force"]
    z=index["full","normal"]
    j=index["full","force"]
    clean=index["clean","force"]
    other=index["wrong","force"]
    delivered=sum(r["delivered"]for r in rows.values())
    allowed=len(keys)==8
    t["decision"].append(dict(seed=i,available=len(keys),cases=len(rows),ready=int(allowed),
             delivered=delivered,natural=x,forced=y,full=z,joint=j,clean=clean,wrong=other,
             ceiling=index["target","force"],stop_harm=sum(r["quiet_effect"]for r in rows.values()),
             permission=int(allowed and y-x>=2),deposit=int(allowed and z-x>=2),
             jointly=int(allowed and j-x>=2),opposite=int(allowed and clean-other>=4),
             expected=int(allowed and j-x>=2 and delivered<=4 and clean>=6)))
