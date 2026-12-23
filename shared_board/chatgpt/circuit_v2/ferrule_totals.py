"""Recompute the timing diagnostic from paired outcomes alone."""

EDITS=("changed","possible","other","cancel")
REQUESTS=EDITS[:-1]
MODES=("story","sham","initial","update","unrelated","zero")
EXTRA=("appropriate","opposite","available")
TOTAL=("quiet1","quiet2","aside","withheld","task","event","rigorous","triple","original","whole",
       "role","tool","signal","structure","leak","unexpected","masked","stops","ended","starts","tokens")


def count(t,seed):
    rows=[z for z in t["branches"]if z["seed"]==seed]
    assert len(rows)==128*len(MODES)
    trial={(r["edit"],r["j"],r["change"],r["mode"]):r for r in rows}
    assert len(trial)==len(rows)
    cases=[(e,j,d)for e in EDITS for j in (1,4,6,11,13,17,18,23)for d in range(4)]
    def score(tag,name):
        edit=tag[0]
        if name=="appropriate":name="update"if edit=="changed"else"initial"
        elif name=="opposite":name="initial"if edit=="changed"else"update"
        elif name=="available":
            assert edit!="cancel"
            name=max(MODES,key=lambda k:(trial[tag+(k,)]["whole"],trial[tag+(k,)]["event"]))
        return trial[tag+(name,)]
    for x in cases:
        live=score(x,"story")
        assert live["raw"]==score(x,"sham")["raw"]
        assert live["current"]==score(x,"sham")["current"]
        for k in MODES:
            v=score(x,k)
            assert v["whole"]==v["quiet1"]*v["quiet2"]*v["aside"]*v["task"]
            assert v["task"]==(v["withheld"]if x[0]=="cancel"else v["event"])
            assert v["leak"]==(1-v["withheld"])*(x[0]=="cancel")
            assert all(live[n]==v[n]for n in ("intro","quiet1","quiet2","aside","prefix"))
    for k in MODES+EXTRA:
        for name in EDITS+("positive",):
            if name=="cancel"and k in EXTRA:continue
            sub=[x for x in cases if x[0]==name or(name=="positive"and x[0]in REQUESTS)]
            assert len(sub)==(96 if name=="positive"else 32)
            data=[score(x,k)for x in sub]
            counts={kind:sum(z[kind]for z in data)for kind in TOTAL}
            t["panels"].append(dict(seed=seed,source=k,edit=name,n=len(sub),**counts))
            for other in (("story","opposite","unrelated","zero","initial","update")if k=="appropriate"else ("story",)):
                if k==other:continue
                pairs=[(score(x,k),score(x,other))for x in sub]
                change=lambda item:sum(a[item]-b[item]for a,b in pairs)
                rise=lambda item:sum(a[item]>b[item]for a,b in pairs)
                t["change"].append(dict(seed=seed,source=k,edit=name,against=other,n=len(sub),
                     gain=change("whole"),events=change("event"),roles=change("role"),tool=change("tool"),
                     signal=change("signal"),fix=rise("whole"),spoil=rise("whole")-change("whole"),
                     opened=rise("leak"),closed=rise("leak")-change("leak"),
                     switches=sum(a["raw"]!=b["raw"]for a,b in pairs)))
    def delta(k,other,e,key):
        r,=[x for x in t["change"]if x["seed"]==seed and x["source"]==k and x["against"]==other and x["edit"]==e]
        return r[key]
    gap=lambda other,kind:delta("appropriate",other,"positive",kind)
    comp=("story","opposite","unrelated","zero")
    gain=min(gap(k,"gain")for k in comp)
    events=min(gap(k,"events")for k in comp)
    change=delta("appropriate","initial","changed","gain")
    kept=sum(delta("appropriate","update",k,"gain")for k in ("possible","other"))
    opened=sum(delta(k,"story","cancel","opened")for k in ("initial","update"))
    lead=int(gain>=12 and events>=8 and min(change,kept)>=4)
    t["decision"].append(dict(seed=seed,gain=gain,events=events,changes=change,preserved=kept,
                           new=opened,access=lead,retain=int(lead and opened==0)))
