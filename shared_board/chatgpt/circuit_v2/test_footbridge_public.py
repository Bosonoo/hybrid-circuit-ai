"""FOOTBRIDGE. Recount the original MILEPOST tests plus exchanged Pen responses."""
import math,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_milepost_public as base
from test_milepost_public import visit,earlier,prior
from footbridge_fit import ARMS,COUNT
from footbridge import STEPS
FORMS=("there","take")
RAW=("fits","choices")
FULL=tuple(k for k in base.TABLE if k!="steps")


def read(k):
    return prior.rows(k,"footbridge")


def norm(rows):
    return [{k:str(v)for k,v in q.items()}for q in rows]


def sub(rows,i,a):
    return [q for q in rows if int(q["seed"])==i and q["arm"]==a]


def tally(rows,k):
    lane=FORMS[k]
    assert len(rows)==270
    add=defaultdict(list)
    for j,(row,(left,right))in enumerate(zip(rows,visit.previous.cases(),strict=True)):
        x,_,m=visit.UNSEEN[left]
        _,_,n=visit.UNSEEN[right]
        q=lambda key:int(row[key])
        assert (q("j"),q("a"),q("b"),q("start"),q("middle"),q("end"))==(j,left,right,x,m,n)
        assert all(q(v)in range(-3,23)for v in ("first","there","take","live","swap0","swap1"))
        for key in ("saved","record"):earlier.mark(row[key])
        peer=int(rows[j^1]["end"])
        assert peer!=n and x==int(rows[j^1]["start"])and int(rows[j^1]["middle"])!=m
        second=q(lane)==n
        both=q("first")==m and second
        change=q("swap"+str(k))
        for key,flag in dict(first=q("first")==m,second=second,complete=both,explicit=q("live")==n,
                 donor=change==peer,switch=both and change==peer,unchanged=q(lane)==change,
                 same=q(lane)==int(rows[j^1][lane]),invalid=q(lane)<0).items():
            add[key].append(int(flag))
    tab={}
    for key,flags in add.items():
        tab[key]=sum(flags)
        tab[key+"_pairs"]=sum(base.pairs(flags))
    return tab,add


def summary(t):
    details={}
    result=defaultdict(list)
    keys={(int(v["seed"]),v["arm"])for v in t["fits"]}
    assert keys and len(keys)==len(t["fits"])and len(t["choices"])==270*len(keys)
    for i,a in sorted(keys):
        tag=dict(seed=i,arm=a)
        row,=sub(t["fits"],i,a)
        assert a in ARMS and i in (1,2,3)and int(row["active"])==COUNT and int(row["state"])==28197
        assert int(row["size"])==52464160 and int(row["rank"])==23 and int(row["count"])==32
        assert float(row["margin"])>10 and float(row["gpu_margin"])>10 and float(row["absolute"])<=1.e4
        assert 1.<=float(row["condition"])<1.e6 and 0.<=float(row["error"])<.001
        assert 0.<=float(row["gpu_error"])<.001 and int(row["peak"])<=13*2**29 and float(row["max"])<86.
        assert 0<float(row["seconds"])<14400
        for k in ("weights","parent","writer","source","script","spec","file","controller","read",
                  "cases","proof","smoke","again","pivots","letters"):earlier.mark(row[k])
        assert row["cases"]==visit.c.hashdata(visit.previous.cases()) and visit.previous.t.c.seal(visit.previous.cases())==earlier.DECK
        assert row["writer"]!=row["parent"]
        for k,lane in enumerate(FORMS):
            sums,info=tally(sub(t["choices"],i,a),k)
            result["access"].append(dict(**tag,form=lane,**sums))
            details[i,a,lane]=sums,info
    for i in sorted({i for i,a in keys}):
        ready=all((i,a)in keys for a in ARMS)
        if not ready:continue
        fits=[sub(t["fits"],i,a)[0]for a in ARMS]
        assert all(len({v[k]for v in fits})==1 for k in
                  ("pivots","rank","condition","parent","controller","read","letters","source","script"))
        assert all(len({v[k]for v in fits})==3 for k in ("weights","writer"))
        old_trials=sub(prior.rows("onward","milepost"),i,"named")
        prev,=sub(prior.rows("runs","milepost"),i,"named")
        assert prev["whole"]==fits[0]["parent"] and len(old_trials)==270
        for lane in FORMS:
            signals=defaultdict(list)
            for j,(q,(s,t)) in enumerate(zip(old_trials,visit.previous.cases(),strict=True)):
                assert int(q["j"])==j and int(q["first_i"])==s and int(q["next_i"])==t
                assert int(q["middle"])==visit.UNSEEN[s][2]and int(q["end"])==visit.UNSEEN[t][2]
                good=int(q["first"])==visit.UNSEEN[s][2]
                last=int(q[lane])==visit.UNSEEN[t][2]
                for key,v in dict(first=good,second=last,explicit=int(q["live"])==int(q["end"]),
                                  complete=good and last).items():signals[key].append(int(v))
            initial={k:sum(v)for k,v in signals.items()}
            initial["complete_pairs"]=sum(base.pairs(signals["complete"]))
            details[i,"native",lane]=initial,signals
            mapped,y=details[i,"mapped",lane]
            native=details[i,"native",lane][0]
            gains=[]
            for a in ("native","average","rotated"):
                old,x=details[i,a,lane]
                gains.append(mapped["complete_pairs"]-old["complete_pairs"])
                repairs=sum(v and not u for u,v in zip(x["second"],y["second"],strict=True))
                spoils=sum(u and not v for u,v in zip(x["second"],y["second"],strict=True))
                assert mapped["second"]-old["second"]==repairs-spoils
                result["deltas"].append(dict(seed=i,form=lane,control=a,repairs=repairs,spoils=spoils,
                      gain=gains[-1],first=mapped["first"]-old["first"],explicit=mapped["explicit"]-old["explicit"]))
            gain=min(gains)
            # Count switches per PAIR. Both original journeys and both changed
            # answers after exchanging only Pen have to be right.
            passed=int(mapped["second"]>=216 and mapped["complete_pairs"]>=108 and mapped["switch_pairs"]>=100
                       and gain>=54 and mapped["explicit"]>=native["explicit"]-3)
            result["threshold"].append(dict(seed=i,form=lane,least=gain,passed=passed))
    return result


def all_tests(t,result,steps):
    keys=sorted({(int(v["seed"]),v["arm"])for v in t["runs"]})
    assert len(t["runs"])==len(keys)
    for i,a in keys:
        assert a in ARMS
        named=sub(steps,i,"named")
        view={k:[dict(v,arm="named")for v in sub(t[k],i,a)]for k in FULL}
        view["writers"]+=sub(t["writers"],i,"baseline")
        view["steps"]=named
        fit,=sub(t["fits"],i,a)
        run,=view["runs"]
        assert fit["writer"]==run["whole"] and run["named"]==fit["parent"]
        assert run["parts"]==fit["weights"] and run["source"]==fit["file"]
        assert int(run["adapted"])==COUNT
        u=sub(t["choices"],i,a)
        for j,(q,z)in enumerate(zip(u,view["onward"],strict=True)):
            assert int(q["j"])==int(z["j"])==j and q["saved"]==z["state"]
            assert all(int(q[k])==int(z[k])for k in ("first","there","take","live"))
        tables,_=base.grade(view,i,"named")
        for k,v in tables.items():result[k].extend(dict(q,arm=a)for q in v)
        if a!="mapped":continue
        tr,=tables["transfer"]
        access=[z for z in result["threshold"]if z["seed"]==i]
        both=len(access)==2 and all(z["passed"]for z in access)
        full=all((i,arm)in keys for arm in ARMS)
        result["decision"].append(dict(seed=i,matched=int(full),switches=int(both),fresh=tr["complete_min"],
          joint=int(full and both and tr["rule_preserved"]and tr["followup"]and tr["report"]and
                   tr["conversational"]and tr["transfer"]and tr["earlier"]and tr["writing"])))


def test():
    elements=visit.previous.cases()
    data=[]
    for j,(u,v)in enumerate(elements):
        x,_,m=visit.UNSEEN[u]
        _,_,n=visit.UNSEEN[v]
        z=visit.UNSEEN[elements[j^1][1]][2]
        data.append(dict(j=j,a=u,b=v,start=x,middle=m,end=n,first=m,there=n,take=n,live=n,
                     swap0=z,swap1=n,record="a"*64,saved="c"*64))
    x=tally(data,0)[0]
    assert x["switch_pairs"]==135 and x["complete_pairs"]==135
    assert tally(data,1)[0]["switch_pairs"]==0
    data[0]["first"]=-2
    assert tally(data,0)[0]["switch_pairs"]==134


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
    if sys.argv[1:]!=["check"]:
        t={k:read(k)for k in (*RAW,*FULL)}
        result=summary(t)
        all_tests(t,result,prior.rows("steps","milepost"))
        for name,v in result.items():assert norm(v)==read(name),name
        print("FOOTBRIDGE",len(t["fits"]),len(t["choices"]),len(t["runs"]),"verified")
    else:print("FOOTBRIDGE pair scoring verified")
