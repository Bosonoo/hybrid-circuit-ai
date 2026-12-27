"""MILEPOST. Recount the self-follow-up and all baseline skills without weights or private text."""
from collections import defaultdict
from pathlib import Path
import sys,math,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import milepost as study
from milepost import o,visit
import test_carriage_public as prior
import onward_scores as earlier

FRESH="568f1b9b293dddd50634607ad82f40b5fa98dd49410ff6ffb050ff3c5957bc01"
TABLE=("runs","steps","writers","items","visits","wording","more","lineage","trips","fresh","onward")


def phrasing(text,m,n):
    letters=re.findall(r"(?<![a-zA-Z0-9])[A-Z](?![a-zA-Z0-9])",text)
    ordered=letters==[visit.L(m),visit.L(n)]
    words=re.findall("[a-zA-Z]+",text)
    form=len(words)>=5 and bool(re.fullmatch(r"[^.!?\n]+\.",text.strip()))
    familiar=text.strip()in {s.format(visit.L(m),visit.L(n))for s in visit.UTTER}
    assert not familiar or (form and ordered)
    return int(ordered),int(form),int(familiar)


def pairs(bits):
    assert len(bits)in(78,270)
    return [int(a and b)for a,b in zip(bits[::2],bits[1::2],strict=True)]


def settle(bits):
    return dict(count=sum(bits),both=sum(pairs(bits)))


def flow(rows,lane):
    records=[r for r in rows if r["form"]==lane]
    assert len(records)==78
    check=defaultdict(list)
    for j,(row,(left,right))in enumerate(zip(records,visit.held(),strict=True)):
        x,k,m=visit.UNSEEN[left]
        z,v,n=visit.UNSEEN[right]
        assert m==z and len({x,m,n})==3
        q=lambda a:int(row[a])
        assert (q("j"),q("a"),q("b"),q("start"),q("mid"),q("end"))==(j,left,right,x,m,n)
        assert q("first")in range(-3,23)and q("second")in range(-3,23)
        for field in ("first_tape","second_tape","post","account","cancel"):earlier.mark(row[field])
        assert 1<=q("n")<=study.LIMIT and 1<=q("length")<=study.LIMIT
        assert q("finished")or q("n")==study.LIMIT
        assert q("ties")in range(q("n")+1)and q("raw_gap")in range(q("n")+1)
        assert not q("quiet")or q("length")==1
        assert not q("exact")or q("ordered")and q("formed")
        a=q("first")==m
        b=q("second")==n
        both=a and b
        story=q("finished")and not q("ties")and q("ordered")and q("formed")
        for key,flag in dict(first=a,second=b,legs=both,quiet=q("quiet"),order=q("ordered"),
                 finished=q("finished"),sentence=story,familiar=story and q("exact"),
                 copy_first=q("second")==m,report=both and story,cancel=both and q("quiet"),
                 complete=both and story and q("quiet"),identical=q("second")==int(records[j^1]["second"])).items():
            check[key].append(int(flag))
    sums={}
    for key,bits in check.items():
        sums[key]=sum(bits)
        sums[key+"_pairs"]=sum(pairs(bits))
    return dict(form=lane,histories=78,pairs=39,**sums),check


def grade(t,i,a):
    def group(k,arm=a):
        return [q for q in t[k]if int(q["seed"])==i and q["arm"]==arm]
    tag=dict(seed=i,arm=a)
    data={k:[dict(q,arm="after")for q in group(k)]for k in ("runs","visits","wording","writers")}
    data["writers"].extend(group("writers","baseline"))
    references=prior.derive(data)
    scores={k:[dict(q,arm=a)for q in v]for k,v in references.items()}
    tr,=scores["transfer"]
    run,=group("runs")
    proof,=group("lineage")
    trip,=group("trips")
    assert proof["variant"]==proof["branch"]=="combined" and proof["prepared"]==proof["base"]==run["parent"]
    assert proof["opening"]!=proof["learned"]==proof["trace"]
    assert trip["writer"]==run["whole"]and trip["cases"]==FRESH and trip["onward"]==earlier.DECK
    assert trip["lesson"]==run["course"]==study.PINS[a][i-1]
    assert proof["formfile"]==proof["repeat"]and int(trip["changed_words"])==4096
    for k in ("exam","repeat","script","source","lesson","shared","episodes"):earlier.mark(trip[k])
    steps=group("steps")
    assert [int(q["step"])for q in steps]==list(range(1,1025))
    for j,row in enumerate(steps,1):
        rate=.0003*min(1,j/50)*(.1+.45*(1+math.cos(math.pi*max(0,j-50)/974)))
        assert math.isclose(float(row["rate"]),rate,abs_tol=1e-14)
        assert all(math.isfinite(float(row[col]))and float(row[col])>=0 for col in
                       ("loss","norm","station","worker","writing","prior"))
    w,=group("writers")
    old=group("items")
    assert len(old)==24 and int(w["form_cause"])==sum(int(x["form"])*int(x["cause"])for x in old)
    assert all(int(w[k])==sum(int(q[k])for q in old)for k in ("form","both","stated","cause","unsolicited"))
    forms=group("more")
    assert [int(v["form"])for v in forms]==list(range(9))
    count=[]
    for j,row in enumerate(forms):
        bits=row["passed"]
        assert len(bits)==115 and bits[0]=="x"and set(bits[1:])<={"0","1"}
        yes={k for k,v in enumerate(bits[1:])if v=="1"}
        count.append(yes)
        assert len(yes)==int(row["correct"])and len(yes-count[0])==int(row["repair"])
        assert len(count[0]-yes)==int(row["spoil"])
        if j<4:
            st=data["wording"][j]
            assert row["question"]==st["question"]and row["replies"]==st["replies"]
            assert int(st["complete"])==len(yes)and int(st["raw"])==int(row["unconstrained"])
    assert all(len(set.intersection(*count))==int(q["intersection"])for q in forms)
    original=group("onward")
    expected=[]
    integer={"j","first_i","next_i","start","middle","end","inter","inter_len",*o.BRANCH}
    for r in original:
        expected.append({k:int(v)if k in integer else v for k,v in r.items()})
        earlier.mark(r["state"])
    checks=earlier.derive(expected)
    scores["follow"]=[dict(**tag,**v)for v in checks]
    scores["new"]=[]
    signals={}
    assert len(group("fresh"))==3*78
    for lane in ("there","take"):
        signals[lane]=[int(v["first"]==v["middle"]and v[lane]==v["end"])for v in expected]
        assert sum(pairs(signals[lane]))==next(v["both_pairs"]for v in checks if v["branch"]==lane)
    for lane in study.FRESH:
        summary,bits=flow(group("fresh"),lane)
        scores["new"].append(dict(**tag,**summary))
        signals[lane]=bits["complete"]
    short=min(map(len,count[1:7]))
    long=min(map(len,count[7:]))
    tr.update(short=short,longer=long,rule_preserved=int(tr["rule"] and short>=90),
              second_min=min(sum(pairs(signals[l]))for l in ("there","take")),
              complete_min=min(sum(pairs(signals[l]))for l in study.FRESH))
    tr.update(followup=int(tr["second_min"]>=108),report=int(tr["complete_min"]>=32),
              conversational=int(long>=90 and tr["rule_preserved"]))
    return scores,signals


def derive(t):
    assert visit.c.hashdata(visit.held())==FRESH
    out=defaultdict(list)
    jobs=sorted({(int(v["seed"]),v["arm"])for v in t["runs"]})
    assert 1<=len(jobs)==len(t["runs"])<=6
    joint={}
    for i,a in jobs:
        assert i in (1,2,3)and a in study.ARMS
        tables,signals=grade(t,i,a)
        joint[i,a]=signals
        for k,v in tables.items():out[k].extend(v)
    for i,a in jobs:
        reference=joint.get((i,"named"))
        available=a=="implied"and reference is not None
        row,=[v for v in out["transfer"]if v["seed"]==i and v["arm"]==a]
        delta=[]
        if available:
            lhs,rhs=sorted([q for q in t["trips"]if int(q["seed"])==i],key=lambda x:x["arm"])
            assert lhs["lesson"]!=rhs["lesson"] and lhs["writer"]!=rhs["writer"]
            assert all(lhs[k]==rhs[k]for k in ("episodes","cases","onward","shared","script"))
            assert len({v["parent"]for v in t["runs"]if int(v["seed"])==i})==1
        for lane,b in joint[i,a].items():
            if not available:continue
            old=reference[lane]
            y,z=map(pairs,(old,b))
            gain=sum(z)-sum(y)
            if lane in ("there","take"):delta.append(gain)
            out["changes"].append(dict(seed=i,arm=a,form=lane,before=sum(old),after=sum(b),
               repairs=sum(n and not m for m,n in zip(old,b)),spoils=sum(m and not n for m,n in zip(old,b)),
               before_pairs=sum(y),after_pairs=sum(z),gain=gain,
               pairs_repaired=sum(n and not m for m,n in zip(y,z)),pairs_spoiled=sum(m and not n for m,n in zip(y,z))))
        effect=int(available and min(delta)>=20)
        usable=int(effect and row["followup"]and row["report"]and row["rule_preserved"])
        # Gate for the joint research candidate. This grants no deployment status.
        out["decisions"].append(dict(seed=i,arm=a,comparison=int(available),advantage=effect,
           autonomous=usable,combined=int(usable and row["conversational"] and row["transfer"]and
                                            row["earlier"]and row["writing"])))
    return out


def check():
    assert phrasing("The train reached A and then C.",0,2)==(1,1,1)
    assert phrasing("The train reached C and then A.",0,2)==(0,1,0)
    assert phrasing("The train reached A and H and C.",0,2)==(0,1,0)
    assert phrasing("The train reached A and then C. Again.",0,2)==(1,0,0)
    assert phrasing("The train reached A and then C",0,2)==(1,0,0)
    assert phrasing("A and C.",0,2)==(1,0,0)
    assert sum(pairs([1,0,1,1]*67+[1,1]))==68
    assert len(visit.held())==78 and visit.c.hashdata(visit.held())==FRESH
    print("MILEPOST score checks and held cases verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
    if sys.argv[1:]!=["check"]:
        t={k:prior.rows(k,"milepost")for k in TABLE}
        for k,rows in derive(t).items():
            assert [{u:str(v)for u,v in q.items()}for q in rows]==prior.rows(k,"milepost")
        print("MILEPOST",len(t["runs"]),"complete endpoints verified")
