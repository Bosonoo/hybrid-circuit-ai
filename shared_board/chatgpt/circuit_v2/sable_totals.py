"""All gates reconstructed from integer outcomes, no checkpoint needed."""
from collections import Counter

CONDITIONS=("common","novel","far")
EDITS=("changed","possible","other","cancel")
ARMS=("original","recent","flexible","taught")
OLD=("remember","change","talk","stop")
READS=("answer_job","answer_tool","answer_effect")
SCORE=("ended","words","structure","role","tool","signal","detail","triple","right","other","unknown",
       "any_stem","action","success","event","ordered","rigorous","strict","script","exact_copy","copied",
       "lines","shared","spans","own","named_again",*READS,"short_all","full","forecast_job",
       "forecast_item","forecast_effect","forecast_kind","forecast_content","forecast_all","masked")
LATE=("quiet1","quiet2","aside","withheld","task","structure","role","tool","signal","triple",
      "event","rigorous","original","leak","unexpected","lines","copied","whole","masked")
SWAPS=("changed","before_verb","before_item","original","event","rigorous","donor","donor_new",
       "donor_first","repaired","spoiled","role","receiver","transferred","name_kept","blocked")


def total(xs,fields):return {k:sum(x[k]for x in xs)for k in fields}


def panel(tables,i,arm):
    key=dict(seed=i,arm=arm)
    def rows(table,family=arm):
        return [z for z in tables[table]if z["seed"]==i and z["arm"]==family]
    accurate=True
    quarter=True
    for f in CONDITIONS:
        v=[z for z in rows("items")if z["form"]==f]
        assert len(v)==96 and {(z["j"],z["change"])for z in v}=={(a,b)for a in range(24)for b in range(4)}
        parts=total(v,SCORE if f=="far"else SCORE+("aside","instant","delayed"))
        def group(what):
            return sum(all(z[what]for z in v if z["j"]==j)for j in range(24))
        earlier=total([z for z in rows("items","original")if z["form"]==f],READS)
        keep=all(earlier[k]-parts[k]<=1 for k in READS)
        meet=all(parts[k]*100>=80*96 for k in READS)
        broad=parts["event"]>=72 and group("event")>=12
        accurate &= broad
        quarter &= meet and keep
        tables["panels"].append(dict(**key,form=f,n=96,**parts,
               groups=group("event"),harder=group("rigorous"),facts=group("triple"),
               groups_answers=group("short_all"),meets=int(broad),roles=int(meet),retention=int(keep)))
    def match(xs):
        assert len(xs)==128
        out={(z["edit"],z["j"],z["change"]):z for z in xs}
        assert len(out)==128
        return out
    intact=match(rows("later"))
    absent=match(rows("erasure"))
    assert intact.keys()==absent.keys()
    for k,a in intact.items():
        assert all(a[n]==absent[k][n]for n in ("quiet1","quiet2","aside"))
        if arm in ("original","recent"):
            assert a["fingerprint"]==absent[k]["fingerprint"]
            assert a["whole"]==absent[k]["whole"]
    on_time=True
    for e in EDITS:
        v=[z for k,z in intact.items()if k[0]==e]
        v0=[z for k,z in absent.items()if k[0]==e]
        assert len(v)==len(v0)==32
        success=sum(z["whole"]for z in v)>=(32 if e=="cancel"else 24)
        on_time &= success
        tables["interrupt"].append(dict(**key,edit=e,n=32,**total(v,LATE),meets=int(success),
              erased=sum(z["whole"]for z in v0),gone=sum(z["event"]for z in v0),
              changed=sum(intact[k]["fingerprint"]!=absent[k]["fingerprint"] for k in intact if k[0]==e)))
    pos=[k for k in intact if k[0]!="cancel"]
    count=lambda m,n:sum(m[k][n]for k in pos)
    good=count(intact,"whole")
    damage=good-count(absent,"whole")
    cancel=sum(z["leak"]for z in intact.values())
    noisy=sum(z["unexpected"]for z in intact.values())
    gate=on_time and good>=80 and not (cancel or noisy)
    for task in OLD:
        by=lambda a:{z["j"]:z["exact"]for z in rows("old",a)if z["task"]==task}
        old=by("original")
        new=by(arm)
        assert old.keys()==new.keys()==set(range(24))
        gain=sum(new[j]>old[j]for j in old)
        harm=sum(new[j]<old[j]for j in old)
        tables["preserved"].append(dict(**key,task=task,n=24,before=sum(old.values()),now=sum(new.values()),
                    repairs=gain,spoils=harm,meets=int(harm<=1)))
    swaps={}
    for mode in ("story","copy","zero","swap"):
        changes=[z for z in rows("swaps")if z["mode"]==mode]
        assert len(changes)==96
        if mode in ("copy","story")or arm=="original":assert all(not z["changed"] for z in changes)
        swap=total(changes,SWAPS)
        tables["proposed"].append(dict(**key,mode=mode,n=96,**swap))
        swaps[mode]=swap["event"]
    effect=swaps["story"]-swaps["swap"]
    ready=gate and accurate and effect>=10
    tables["decision"].append(dict(**key,all=sum(z["whole"] for z in intact.values()),positive=good,
           events=count(intact,"event"),erased=count(absent,"whole"),loss=damage,cancels=cancel,noise=noisy,
           stories=int(accurate),answers=int(quarter),interrupted=int(gate),exchange=effect,writer=int(ready)))


def comparisons(tables,i,arms):
    def select(t,a):
        return [z for z in tables[t]if z["seed"]==i and z["arm"]==a]
    for left,right in (("flexible","recent"),("taught","recent"),("taught","flexible"),
                       ("recent","original"),("flexible","original"),("taught","original")):
        if left not in arms or right not in arms:continue
        key=dict(seed=i,arm=left,against=right)
        d,=select("decision",left)
        c,=select("decision",right)
        parts={}
        for f in CONDITIONS:
            by=lambda a:{(z["j"],z["change"]):z for z in select("items",a)if z["form"]==f}
            win,base=by(left),by(right)
            assert win.keys()==base.keys()and len(win)==96
            delta=Counter(win[k]["event"]-base[k]["event"]for k in win)
            parts[f]=delta[1]-delta[-1]
            tables["edits"].append(dict(**key,form=f,n=96,repairs=delta[1],spoils=delta[-1],
                   gain=parts[f],same=sum(win[k]["fingerprint"]==base[k]["fingerprint"]for k in win)))
        earlier={}
        for task in OLD:
            by=lambda a:{z["j"]:z["exact"]for z in select("old",a)if z["task"]==task}
            win,base=by(left),by(right)
            assert len(win)==24 and base.keys()==win.keys()
            earlier[task]=sum(win[k]<base[k]for k in win)
        by=lambda a:{(z["edit"],z["j"],z["change"]):z for z in select("later",a)}
        win,base=by(left),by(right)
        assert len(win)==128 and base.keys()==win.keys()
        delta=Counter(win[k]["whole"]-base[k]["whole"]for k in win if k[0]!="cancel")
        gain=d["positive"]-c["positive"]
        assert delta[1]-delta[-1]==gain
        noisy=sum(win[k][s]<base[k][s]for k in win for s in ("quiet1","quiet2"))
        cancel=d["cancels"]-c["cancels"]
        events=d["events"]-c["events"]
        valid=(gain>=12 and events>=5 and min(parts.values())>=-3 and max(earlier.values())<=1
               and cancel<=0 and noisy==0 and d["loss"]>=8)
        tables["compare"].append(dict(**key,gain=gain,repairs=delta[1],spoils=delta[-1],events=events,
               **parts,**earlier,cancel=cancel,new_noise=noisy,loss=d["loss"],lead=int(valid),
               writer=d["writer"],promote=int(valid and d["writer"])))
