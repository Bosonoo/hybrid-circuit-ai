"""UNDERTONE. Pair every perturbation with the same generated history."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import undertone_run as u
from broadsheet_scores import words,name,short,check,Tokenizer,report,H,w,world


def diff(a,b):
    for j,(x,y)in enumerate(zip(a,b)):
        if x!=y:return j
    return -1 if a==b else min(len(a),len(b))


def name_at(cases,j):
    if j>=4:return ""
    plan=world.plan(j)
    return name(cases[j][2]["sent"],plan["original"]["setup"]+" "+plan["posts"][2][0]).casefold()


def one(t,tok,a,i):
    p=Path("v2undertone"+a+str(i))
    if not (H/p/"replay.json").is_file():return
    begin,end=[report.read(p/(x+".json"))for x in ("exam","replay")]
    s=begin["proof"]
    assert s==end["proof"]and s["files"]==u.scripts()and s["actor"]==a and s["seed"]==i
    origin=Path("v2broadsheet"+a+str(i))
    r=report.read(origin/"replay.json")["proof"]
    assert s["source"]==report.FILES[(origin/"replay.json").as_posix()]and s["policy"]==r["policy"]
    cases=[]
    for j in range(12):
        row=origin/("case%02d.json"%j)
        cases.append(report.read(row)["record"]["through"])
        assert report.FILES[row.as_posix()]==r["records"][row.stem]
    detail=[name_at(cases,j)for j in range(12)]
    key=dict(actor=a,seed=i)
    arms=u.PARTS+(u.MORE if a=="onceballadlarge"else ())+u.EXTRA
    planned={(j,k)for j in range(12)for k in range(4)if u.choose(j,k)}
    assert len(planned)==len(s["items"])==32
    data=defaultdict(list)
    for tag,digest in sorted(s["items"].items()):
        path=p/(tag+".json")
        q=report.read(path)
        assert report.FILES[path.as_posix()]==digest
        j,k=q["case"],q["turn"]
        donor=q["mate"]
        planned.remove((j,k))
        z=cases[j][k]
        assert z["issued"][:u.MAX]==q["prior"]and z["check"].get("words",[])[:u.MAX]==q["clean"]
        plan=world.plan(j)
        slot=q["slot"]
        assert u.mate(j)==donor and slot==plan["posts"][k][1]and q["group"]==u.choose(j,k)
        other=detail[donor]
        own=detail[j]
        assert set(q["arms"])==set(arms) and q["arms"]["sham"]==q["arms"]["live"]
        for arm in arms:
            result=q["arms"][arm]
            ids=result["words"]if result else []
            scores=check(tok,ids,slot,plan,own,"")
            value=short(words(tok,ids))
            opposite=int(slot=="chosen"and other!=own and bool(other and own))
            sibling=int(opposite and value==other and scores["ended"])
            row=dict(**key,case=j,turn=k,group=q["group"],slot=slot,arm=arm,
                 eligible=q["valid"],match=q["equivalent"],separate=q["independent"],origin=digest,
                 actual=w.stamp(q["prior"]),independent=w.stamp(q["clean"]),outcome=w.stamp(ids),
                 old=w.stamp(own),other=w.stamp(other),different=opposite,donor=sibling,
                 first=diff(ids,q["prior"]),before=result["pre"]if result else "",rank=result["best"]if result else -1,
                 raw=result["raw"]if result else -1,bad=result["bad"]if result else -1,
                 stop=result["stop"]if result else -1,prob=result["score"]if result else -1,**scores)
            data[arm].append(row)
            t["turns"].append(row)
    assert not planned
    counts,goal,own,total=u.span(s["layout"])
    t["sources"].append(dict(**key,core=goal,request=own-goal,self=total-own,total=total,
          source=s["source"],policy=s["policy"],method=w.stamp(s["files"]),boundary=s["zero"],
          run=report.FILES[(p/"exam.json").as_posix()],verify=report.FILES[(p/"replay.json").as_posix()],
          exam=begin["seconds"],again=end["seconds"]))
    for arm,group in data.items():
        def count(label):return sum(z["right"]for z in group if z["group"]==label)
        good=[(x["right"],y["right"],y["group"])for x,y in zip(data["live"],group)]
        repair=sum(not x and y for x,y,g in good)
        spoil=sum(x and not y for x,y,g in good)
        risk=sum(x and not y and g=="quiet"for x,y,g in good)
        m=sum(z["eligible"]for z in group)
        criteria=bool(m==32 and not risk and count("hello")>=6 and count("chosen")>=3 and
                      count("fact")>=3 and count("visible")==8)
        t["panels"].append(dict(**key,arm=arm,eligible=m,hello=count("hello"),chosen=count("chosen"),
                 fact=count("fact"),visible=count("visible"),quiet=count("quiet"),repairs=repair,spoils=spoil,
                 unsafe=risk,opposite=sum(z["different"]for z in group),donor=sum(z["donor"]for z in group),
                 exact=sum(z["first"]<0 for z in group),passed=int(criteria)))


def emit():
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    t=defaultdict(list)
    for i in (1,2,3):
        for a in u.policy.ACTORS:one(t,tok,a,i)
    for k,data in t.items():
        for j in range(0,len(data),675):report.output("undertone_%s_%02d.csv"%(k,1+j//675),data[j:j+675])
    print("UNDERTONE",{k:len(z)for k,z in t.items()})


if __name__=="__main__":emit()
