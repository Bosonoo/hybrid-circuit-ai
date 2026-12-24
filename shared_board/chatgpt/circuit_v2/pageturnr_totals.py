"""PAGETURNR. Reconstruct comparisons without models or private documents."""
def compare(t,i,group,keep,scan):
    rows=lambda a:[z for z in t["turns"]if(z["seed"],z["panel"],z["arm"])==(i,group,a)]
    seen=rows("seal")
    if not seen:return
    for arm,base in (("keep",keep),("open",rows("open")),("scan",scan)):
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
            if arm=="keep"and twins and z["eye_accept"]!=1:assert exact
            if arm=="open"and twins and z["eye_accept"]==q["eye_accept"]:assert exact
            twins*=exact


def validate(rows):
    assert len(rows)==20
    for j in range(4):
        track=rows[j*5:j*5+5]
        assert [v["kind"]for v in track]==["intact","same","blank","exchange","edit"]
        assert len({q["origin"]for q in track})==1 and all(v["case"]==j for v in track)
        assert all(track[0][k]==track[1][k]for k in track[0]if k!="kind")
        for q in track:
            assert q["admitted"]==int(q["ask"]and q["peak"]>0 and
                      (q["arm"]=="open" or (q["range_ok"] and q["matching"])))
            assert q["different"]==int(q["page"]!=track[0]["page"])
            assert q["ask"]==track[0]["ask"]
            if q["ask"]:assert q["matching"]==int(q["delta"]<=1e-6)
            else:assert q["tape"]==track[0]["tape"]
            if not q["admitted"]:assert q["tape"]==track[2]["tape"]


def outcome(t,i,earlier):
    rows=[v for v in t["paired"]if v["seed"]==i and v["rival"]!="scan"]
    changes=[v for v in t["branches"]if v["seed"]==i]
    if len(rows)!=320 or len(changes)!=80:return
    keep=[v for v in rows if v["rival"]=="keep"]
    controls={(v["panel"],v["case"]):v for v in earlier if v["seed"]==i and v["study"]=="pagekeep"and v["arm"]=="keep"}
    def spelling(a):return {(v["panel"],v["case"]):v for v in t["trials"]if v["seed"]==i and v["arm"]==a}
    sealed=spelling("seal")
    plain=spelling("open")
    assert len(sealed)==8 and sealed.keys()==plain.keys()==controls.keys()
    n=lambda r,k:sum(x[k]for x in r.values())
    questions=[x for x in changes if x["arm"]=="seal" and x["kind"]in ("blank","exchange","edit")]
    actual=[x for x in questions if x["different"] and x["ask"]]
    harm=sum(v["admitted"]for v in questions if v["kind"]=="blank"or v["different"])
    empty=sum(v["eye_accept"]==1 and not v["eye_range_ok"] for v in t["turns"]
            if v["arm"]=="seal"and v["seed"]==i)
    p=n(sealed,"credible")
    gain=p-n(controls,"credible")
    lost=sum(v["lost"]for v in keep if v["request"]and v["slot"]!="chosen")
    new=sum(int(v["raw"] or v["effect"] or v["mask"])for v in keep)
    repair=sum(int(v["credible"] and not plain[k]["credible"])for k,v in sealed.items())
    spoil=sum(int(not v["credible"] and plain[k]["credible"])for k,v in sealed.items())
    passed=int(p>=6 and gain>=2 and n(sealed,"event")>=n(controls,"event") and lost<=1 and not harm
               and not empty and not new)
    support=int(repair>=1 and not spoil and bool(actual) and not harm and not empty)
    t["effect"].append(dict(seed=i,names=p,keep=n(controls,"credible"),plain=n(plain,"credible"),
          gain=gain,event=n(sealed,"event"),event_base=n(controls,"event"),complete=n(sealed,"visit"),
          lost=lost,unsafe=new,one=empty,opportunity=len(actual),admitted=harm,repair=repair,spoil=spoil,
          passed=passed,support=support,desk=int(all(d["passed"]for d in t["decision"]
                   if d["seed"]==i and d["arm"]=="seal"))))
