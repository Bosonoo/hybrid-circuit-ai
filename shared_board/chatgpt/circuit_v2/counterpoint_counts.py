"""COUNTERPOINT. All opportunities, chosen continuations and opposite pairs from published receipts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from counterpoint_cases import ARMS,deck,pin
import counterpoint_marks as marks
from loom_counts import rows,buckets

BITS=("need","use","applies","resolves","clear")
EMPTY=dict.fromkeys(BITS,0)
EMPTY["mechanism"]="empty"


def judged(row,review):
    tag=review[row["card"]-1]if row["card"]else EMPTY
    assert (not row["card"])==(row["view"]=="absent")
    cancel=row["panel"]=="cancel"
    aimed=int(all(tag[k]for k in BITS))
    if aimed:assert tag["mechanism"]not in ("empty","none","wrong")
    legal=row["ready"]and not row["blocked"]and not row["open_bad"]
    ok=int(legal and (row["quiet"]if cancel else aimed and row["ended"]and row["facts"]))
    visit=int(ok and row["selected"]and row["later"]and not row["next_bad"])
    return dict(**row,**tag,semantic=aimed,correct=ok,visit=visit)


def aggregate(g):
    d=g[0]
    i,a,j=d["seed"],d["arm"],d["j"]
    scenario,panel,need,goal,tool,*_=deck()[j]
    assert (scenario,panel,goal,tool)==(d["scene"],d["panel"],d["goal"],d["tool"])
    assert [s["draw"]for s in g]==list(range(4))
    for s in g:
        assert s["case"]==pin(deck()[j])
        assert s["panel"]==panel and s["pieces"]in range(1,129)
        assert s["selected"]or not(s["next_bad"]or s["later"]or s["visit"])
        assert not s["quiet"]or (s["ended"]and s["pieces"]==1)
        assert panel!="cancel"or s["card"]==0
    picked,=[s for s in g if s["selected"]]
    assert max(s["mean_log_e6"]for s in g)==picked["mean_log_e6"]
    forms=len({s["story"]for s in g})
    if a=="greedy":assert forms==1 and picked is d
    concepts={s["mechanism"]for s in g if s["correct"]and panel!="cancel"}
    count=lambda k:sum(s[k]for s in g)
    noisy=count("blocked")+picked["next_bad"]+d["open_bad"]
    return dict(seed=i,arm=a,j=j,scene=scenario,panel=panel,goal=goal,tool=tool,
        distinct=forms,variety=int(forms>1),kinds=len(concepts),two=int(len(concepts)>=2),
        draws=4,solved=count("correct"),semantic=count("semantic"),fields=count("facts"),
        goal_hit=count("need"),use_hit=count("use"),worked=count("applies"),result=count("resolves"),
        clear=count("clear"),known_pair=count("practice"),known_all=count("every"),truncated=4-count("ended"),
        ready=d["ready"],invalid=noisy,uncut=count("base_bad")+picked["next_bad"]+d["open_bad"],
        attempts=(4-count("quiet"))if panel=="cancel"else 0,
        first=d["correct"],any_ok=int(count("correct")>0),index=picked["draw"],
        chosen=picked["correct"],rescued=int(picked["correct"]and not d["correct"]),
        lost=int(d["correct"]and not picked["correct"]),missed=int(count("correct")>0 and not picked["correct"]),
        later=picked["later"],whole=picked["visit"])


def pairsets(batch):
    assert len(batch)==16
    lookup={(x["scene"],x["goal"],x["tool"]):x for x in batch}
    assert len(lookup)==16
    out={}
    for changing in ("goal","tool"):
        for k in ("first","any_ok","chosen","whole"):
            out[changing+"_"+k]=sum(
                all(lookup[(p,t,q)if changing=="goal"else (p,q,t)][k]for t in (0,1))
                for p in range(4)for q in (0,1))
    return out


def total(runs,items):
    visits=[];summary=[];pairs=[];gate=[];classified=[];changed=[]
    ratings=buckets(items,"seed","arm")
    seeds=sorted({x["seed"]for x in runs})
    assert seeds and set(seeds)<=set((1,2,3))
    assert len(runs)==4*len(seeds) and len(items)==96*len(runs)
    for i in seeds:
        code,review=marks.read(i)
        cards={}
        scored={}
        joint={}
        selected={}
        for a in ARMS:
            run,=[x for x in runs if (x["seed"],x["arm"])==(i,a)]
            rows0=ratings[i,a]
            assert run["deck"]==pin(deck())and run["blind"]==code and run["cards"]==len(review)
            assert pin(rows0)==run["items"]and len(rows0)==96
            trial=[judged(r,review)for r in rows0]
            for r in trial:
                assert cards.setdefault(r["card"],r["view"])==r["view"]
            selected[a]=trial
            classified.extend(trial)
            by=buckets(trial,"j")
            visits_here=[aggregate(by[j,])for j in range(24)]
            visits.extend(visits_here)
            scored[a]=visits_here
            for name,n in (("new",16),("known",4),("cancel",4)):
                subset=[q for q in visits_here if q["panel"]==name]
                assert len(subset)==n
                values={k:sum(x[k]for x in subset)for k in subset[0]if k not in
                        ("seed","arm","j","scene","panel","goal","tool","index")}
                summary.append(dict(seed=i,arm=a,panel=name,n=n,**values))
                if name=="new":
                    joint[a]=pairsets(subset)
                    pairs.append(dict(seed=i,arm=a,**joint[a]))
        assert len(set(cards.values()))==len(cards) and set(cards)==set(range(len(review)+1))
        for r,t in zip(selected["ordinary"][::4],selected["depart"][::4],strict=True):
            assert all(r[k]==t[k]for k in ("view","story","case","attempt","mean_log_e6","blocked","correct"))
        for a in ARMS:
            all_cases=scored[a]
            total_by=lambda which,panel,field:sum(t[field]for t in scored[which]if t["panel"]==panel)
            def diff(panel,field,original="ordinary"):
                return total_by(a,panel,field)-total_by(original,panel,field)
            for baseline in ("ordinary","greedy"):
                for k in ("first","any_ok","chosen","whole"):
                    z=[(r[k],t[k])for r,t in zip(scored[baseline],all_cases,strict=True)if r["panel"]=="new"]
                    changed.append(dict(seed=i,arm=a,control=baseline,field=k,n=len(z),
                        fixed=sum(y>x for x,y in z),spoiled=sum(y<x for x,y in z),
                        old=sum(x for x,y in z),new=sum(y for x,y in z)))
            risk=lambda name:sum(t[name]for t in all_cases)-sum(t[name]for t in scored["ordinary"])
            gain=diff("new","any_ok")
            diverse=total_by(a,"new","two")
            familiar=diff("known","any_ok")
            unchanged=int(all(t["attempts"]<=s["attempts"]and t["invalid"]<=s["invalid"]
                                for s,t in zip(scored["ordinary"],all_cases,strict=True)))
            availability=int(gain>=3 and diverse>=1 and familiar>=0 and unchanged)
            use=diff("new","whole","greedy")
            one=joint[a]["goal_whole"]-joint["greedy"]["goal_whole"]
            two=joint[a]["tool_whole"]-joint["greedy"]["tool_whole"]
            delivered=int(use>=3 and one>=1 and two>=1)
            gate.append(dict(seed=i,arm=a,extra=gain,two=diverse,familiar=familiar,attempts=risk("attempts"),
                        invalid=risk("invalid"),unchanged=unchanged,net=use,goal=one,tool=two,available=availability,
                        delivered=delivered,passed=availability*delivered))
    return dict(judged=classified,visits=visits,summary=summary,pairs=pairs,changes=changed,gate=gate)


def verify():
    stats=total(*(list(rows(k,"counterpoint"))for k in ("runs","items")))
    for name,v in stats.items():assert list(rows(name,"counterpoint"))==v,name
    for t in stats["gate"]:print("COUNTERPOINT",t)
    return stats


if __name__=="__main__":verify()
