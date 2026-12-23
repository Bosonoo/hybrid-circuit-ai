"""All gates reconstructed from integer outcomes, no checkpoint needed."""
from collections import Counter

CONDITIONS=("common","novel","far")
EDITS=("changed","possible","other","cancel")
ARMS=("original","persist","forecast","renew")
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
    complete=True
    short=True
    on_time=True
    for f in CONDITIONS:
        v=[z for z in rows("items")if z["form"]==f]
        assert len(v)==96 and {(z["j"],z["change"])for z in v}=={(a,b)for a in range(24)for b in range(4)}
        parts=total(v,SCORE if f=="far"else SCORE+("aside","instant","delayed"))
        def group(what):
            return sum(all(z[what]for z in v if z["j"]==j)for j in range(24))
        earlier=total([z for z in rows("items","original")if z["form"]==f],READS)
        keep=all((earlier[k]-parts[k])*100<=2*96 for k in READS)
        meet=all(parts[k]*100>=80*96 for k in READS)
        broad=parts["event"]>=48 and group("event")>=8
        complete &= broad
        short &= meet and keep
        tables["panels"].append(dict(**key,form=f,n=96,**parts,
               groups=group("event"),harder=group("rigorous"),facts=group("triple"),
               groups_answers=group("short_all"),meets=int(broad),roles=int(meet),retention=int(keep)))
    visits=rows("later")
    whole=sum(z["whole"]for z in visits)
    assert len(visits)==128
    for e in EDITS:
        v=[z for z in visits if z["edit"]==e]
        assert len(v)==len(set((z["j"],z["change"])for z in v))==32
        success=sum(z["whole"]for z in v)>=(32 if e=="cancel"else 24)
        on_time &= success
        tables["interrupt"].append(dict(**key,edit=e,n=32,**total(v,LATE),meets=int(success)))
    ensure=True
    for task in OLD:
        by=lambda a:{z["j"]:z["exact"]for z in rows("old",a)if z["task"]==task}
        old=by("original")
        new=by(arm)
        assert old.keys()==new.keys()==set(range(24))
        gain=sum(new[j]>old[j]for j in old)
        harm=sum(new[j]<old[j]for j in old)
        same=(harm-gain)*100<=24*2
        criterion=same and (task!="stop"or harm==0)and(task!="talk"or sum(new.values())*100>=80*24)
        ensure &= criterion
        tables["preserved"].append(dict(**key,task=task,n=24,before=sum(old.values()),now=sum(new.values()),
                    repairs=gain,spoils=harm,meets=int(criterion)))
    for mode in ("story","copy","zero","swap"):
        changes=[z for z in rows("swaps")if z["mode"]==mode]
        assert len(changes)==96
        if mode in ("copy","story")or arm=="renew":assert all(not z["changed"] for z in changes)
        tables["proposed"].append(dict(**key,mode=mode,n=96,**total(changes,SWAPS)))
    passed=complete and short and on_time and ensure
    tables["decision"].append(dict(**key,history=whole,stories=int(complete),short=int(short),
                         interrupted=int(on_time),earlier=int(ensure),meets=int(passed)))


def comparisons(tables,i,arms):
    for left,right in (("persist","original"),("forecast","original"),
                       ("renew","original"),("forecast","persist"),("forecast","renew")):
        if left not in arms or right not in arms:continue
        decision={z["arm"]:z for z in tables["decision"]if z["seed"]==i}
        delta=decision[left]["history"]-decision[right]["history"]
        lead=delta*100>=10*128
        valid=lead and bool(decision[left]["meets"])
        details=[]
        for f in CONDITIONS:
            p={z["arm"]:z for z in tables["panels"]if z["seed"]==i and z["form"]==f}
            a,b=p[left],p[right]
            diff=a["event"]-b["event"]
            enough=diff>=(0 if f=="common"else 10)
            uses=(a["lines"]>0 and b["lines"]>0 and
                (a["copied"]*b["lines"]-b["copied"]*a["lines"])*100<=5*a["lines"]*b["lines"])
            valid &= enough and uses
            pick=lambda arm:{(z["j"],z["change"]):z for z in tables["items"]
                    if z["seed"]==i and z["arm"]==arm and z["form"]==f}
            winner,other=pick(left),pick(right)
            assert len(winner)==96 and winner.keys()==other.keys()
            change=Counter(winner[k]["event"]-other[k]["event"]for k in winner)
            assert change[1]-change[-1]==diff
            details.append(dict(seed=i,arm=left,against=right,form=f,n=96,old=b["event"],new=a["event"],
                  repairs=change[1],spoils=change[-1],gain=diff,meets=int(enough),reuse=int(uses),
                  same=sum(winner[k]["fingerprint"]==other[k]["fingerprint"]for k in winner),
                  delayed=delta,time_gate=int(lead)))
        for q in details:tables["compare"].append(dict(**q,promote=int(valid)))
