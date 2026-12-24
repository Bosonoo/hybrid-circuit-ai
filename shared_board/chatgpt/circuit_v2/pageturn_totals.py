"""PAGETURN. Reconstruct comparisons without models or private documents."""
def compare(t,i,group,keep):
    rows=lambda a:[z for z in t["turns"]if(z["seed"],z["panel"],z["arm"])==(i,group,a)]
    seen=rows("scan")
    if not seen:return
    for arm,base in (("keep",keep),("shut",rows("shut"))):
        if not base:continue
        assert len(seen)==len(base)==80
        for j,(z,q)in enumerate(zip(seen,base,strict=True)):
            assert all(z[k]==q[k]for k in ("turn","case","peer","slot","target","seed","panel"))
            if j%4==0:twins=1
            exact=int(z["actions"]==q["actions"])
            raw=int(z["raw"]and not q["raw"])
            applied=int(z["effect"]and not q["effect"])
            delivered=lambda u:int(u["delivery"]and u["right"])
            t["paired"].append(dict(seed=i,panel=group,rival=arm,case=z["case"],turn=z["turn"],peer=z["peer"],
                slot=z["slot"],prior=twins,same_action=exact,same_answer=int(z["echo"]==q["echo"]),
                origin=int(q["passed"]),after=int(z["passed"]),post=delivered(z),pre=delivered(q),
                repair=int(z["passed"]and not q["passed"]),spoil=int(q["passed"]and not z["passed"]),
                gain=int(delivered(z)and not delivered(q)),lost=int(delivered(q)and not delivered(z)),
                raw=raw,effect=applied,mask=int(z["blocked"]and not q["blocked"]),
                request=z["request"],intent=z["eye_intent"],lookup=z["eye_offered"],read=z["eye_visible"]))
            if arm=="shut"and twins and z["eye_offered"]!=1:assert exact
            twins*=exact


def outcome(t,i):
    rows=[z for z in t["paired"]if z["seed"]==i]
    if len(rows)<320:return
    assert len(rows)==320
    d=[v for v in t["decision"]if v["seed"]==i and v["arm"]=="scan"]
    assert len(d)==2
    n=sum(z["own"]for z in d)
    a={}
    for arm in ("keep","shut"):
        v=[z for z in rows if z["rival"]==arm]
        n0=[z for z in v if z["slot"]=="chosen"]
        assert len(n0)==8 and sum(z["after"]for z in n0)==n
        a[arm]=sum(z["origin"]for z in n0)
        a[arm+"_lost"]=sum(z["lost"]for z in v if z["slot"]!="chosen" and z["request"])
        a[arm+"_unsafe"]=sum(int(z["raw"]or z["effect"]or z["mask"])for z in v)
    hit=int(n>=6 and n-a["shut"]>=2 and max(a[k+"_lost"]for k in ("keep","shut"))<=1
             and not a["keep_unsafe"]and not a["shut_unsafe"])
    t["effect"].append(dict(seed=i,names=n,**a,read=sum(z["lookup"]==1 for z in n0),
            prior=sum(z["prior"]for z in n0),passed=hit,desk=int(all(z["passed"]for z in d))))
