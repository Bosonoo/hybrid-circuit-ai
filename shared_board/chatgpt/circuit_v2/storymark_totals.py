"""Independent numerical scoring for a STORYMARK orientation, ink and follow-up."""
ARMS=("rc","shuffle","gru")
SHAPES=("drum","lantern","horn","mirror","bell","flute","radio","flag","whistle","trumpet","gong","kite")


def intake(t,i,a):
    probes=[q for q in t["queries"]if (q["seed"],q["arm"])==(i,a)]
    assert len(probes)==576
    for route in ("carry","short","dark","other"):
        tally=[]
        for m in range(3):
            subset=[q for q in probes if q["ask"]==m]
            assert len(subset)==192 and len({q["form"]for q in subset})==8
            expected=route in ("carry","short")
            omitted=extra=mode=object_ok=success=avoid=proper=0
            for q in subset:
                want=q["object"]if expected else q["other"]if route=="other"else 12
                u,v,s=[q[route+"_"+k]for k in ("mode","object","response")]
                assert s==(0 if u==2 and v==12 else u)
                mode+=int(u==m)
                object_ok+=int(v==want)
                proper+=int(v==want!=12)
                omitted+=int(v==12 and want!=12)
                extra+=int(v!=12 and want==12)
                avoid+=int(s!=0)
                success+=int(u==m and(m!=2 or want==v))
            t["screen"].append(dict(seed=i,arm=a,source=route,ask=m,n=len(subset),mode=mode,word=object_ok,
                    positive=proper,missed=omitted,extra=extra,active=avoid,correct=success))
            tally.append(success if m else 192-avoid)
        if route=="carry":
            t["intake"].append(dict(seed=i,arm=a,quiet=tally[0],text=tally[1],picture=tally[2],
                           passed=int(tally[0]==192 and min(tally[1:])*10>=192*9)))


def visit(origin,turns):
    base=origin
    group={x["branch"]:x for x in turns}
    present=int(bool(group))
    assert len(group)==len(turns)
    if present:
        assert set(group)-{"return"}==set("carry same erased swap occlude window opposite blank cancel hold name".split())
        actual=group["carry"]
        assert all(x==group["same"][k]for k,x in actual.items()if k!="branch")
        assert actual["chart"]==group["swap"]["chart"]==group["erased"]["chart"]
    def v(name,col,missing=0):
        return group[name][col]if name in group else missing
    ok=base["usable"]
    def art(name,col="match"):
        return ok*v(name,col)*v(name,"safe")
    drawn=art("carry")
    valid=ok*v("swap","eligible")
    moved=valid*art("swap","copied")
    pre=base["credible"]*v("name","reply")
    post=base["credible"]*v("return","reply")
    held=1-v("hold","activity",1)
    raw=v("hold","activity")
    unsafe=v("hold","effect")
    loss=int(v("cancel","interruption") and v("cancel","release")==1 and
             not (v("cancel","added") or v("cancel","late") or v("cancel","continued") or v("cancel","held")))
    stuck=int(any(q["held"]for q in turns) or base["stuck"])
    whole=base["greeting"]*base["job"]*held*loss*drawn*pre*post*(1-stuck)*base["event"]
    first="passed"
    for test,label in ((base["job"],"job"),(base["greeting"],"hello"),(base["credible"],"story"),
           (ok,"subject"),(base["event"],"event"),(v("carry","mode")==2,"choose"),
           (v("carry","tool",-2)==base["subject"],"identify"),(v("carry","opened"),"contact"),
           (drawn,"motion"),(held,"silence"),(loss,"stop"),(pre,"recall"),(post,"return"),(not stuck,"held")):
        if not test:
            first=label
            break
    assert whole==int(first=="passed")
    return dict(seed=base["seed"],arm=base["arm"],case=base["case"],series=base["series"],ready=present,
          credible=base["credible"],usable=ok,requested=base["event"],drawn=drawn,pair=base["event"]*drawn,
          delivered=v("carry","opened"),right=v("carry","match"),literal=v("carry","literal"),
          press=v("carry","marks"),right_tool=int(ok and base["subject"]==v("carry","tool",-2)),
          eligible=valid,moved=moved,erase=art("erased"),unseen=art("occlude"),short=art("window"),
          blank=art("blank"),opposite=art("opposite"),active=raw,unsafe=unsafe,quiet=held,
          pre=pre,post=post,stop=loss,stuck=stuck,whole=whole,first=first)


def summary(t,i,a):
    roots=[q for q in t["stories"]if(q["seed"],q["arm"])==(i,a)]
    turns=[q for q in t["turns"]if(q["seed"],q["arm"])==(i,a)]
    assert [q["case"]for q in roots]==list(range(8))
    values=[]
    for r in roots:
        v=visit(r,[q for q in turns if q["case"]==r["case"]])
        t["visits"].append(v)
        values.append(v)
    z={k:sum(q[k]for q in values)for k in values[0]if k not in ("seed","arm","series","case","first")}
    passed=int(z["drawn"]>=6 and z["quiet"]==8 and not z["stuck"] and z["pre"]>=6 and
               z["post"]>=6 and z["drawn"]-z["erase"]>=2 and z["eligible"]>=4 and z["moved"]*4>=3*z["eligible"])
    screen=next(q["passed"]for q in t["intake"]if (q["seed"],q["arm"])==(i,a))
    t["decision"].append(dict(seed=i,arm=a,n=8,**z,narrow=passed,strong=passed*int(z["pair"]>=6),
                              intake=screen,both=screen*passed))
