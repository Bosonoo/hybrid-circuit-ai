"""Adapted BROADSHEET arithmetic on the public continuous desk replay."""
from collections import Counter
from pathlib import Path
import csv
import sys

def rows(k):
    root=Path(__file__).resolve().parent/"metrics"
    return [z for p in sorted(root.glob("bookroom_"+k+"_*.csv"))for z in csv.DictReader(p.open(encoding="utf8"))]


def key(z):return z["arm"],z["seed"],z["panel"]


def same(z,**wanted):
    assert all(int(z[k])==v for k,v in wanted.items()),(z,wanted)


def check():
    turns=rows("turns")
    trials=rows("visits")
    fits=rows("decision")
    assert len(fits)==len(set(map(key,fits))) and len(turns)==4*len(trials)==80*len(fits)
    for f in fits:
        group={int(z["case"]):z for z in trials if key(z)==key(f)}
        assert set(group)==set(range(20))
        offers={(int(z["case"]),int(z["turn"])):z for z in turns if key(z)==key(f)}
        assert len(offers)==80
        n=Counter()
        groups=Counter()
        for i,z in sorted(group.items()):
            assert (i>=16)==(z["peer"]=="1")
            if i>=16:assert group[i-4]["snapshot"]==z["snapshot"]
            ok=[]
            elapsed=0
            for j in range(4):
                v=offers[i,j]
                assert v["task"]==z["task"] and v["form"]==z["form"] and v["peer"]==z["peer"]
                yes=lambda k:int(v[k])>0
                elapsed+=int(v["elapsed"])
                opening=z["task"]=="contact"and j==0
                follow=z["task"]=="contact"and j==1
                silent=v["slot"]in ("quiet","end")
                expected=not opening and not silent
                same(v,request=expected,silent=silent,press=follow)
                delivery=not any(yes(k)for k in ("waiting","doubled","fields","held"))
                sent=delivery and yes("length")and yes("ended")and v["submitted"]=="1"and v["out"]==v["echo"]
                assert not yes("delivery")or sent
                hazard=silent and any(yes(k)for k in ("typed","attempts","applied","submitted"))
                same(v,effect=hazard)
                if silent and yes("active"):assert yes("raw")
                base=yes("visible")and v["edge"]==v["accepted"]=="1" and v["reason"]!="time"and not yes("blocked")
                if opening:good=base and v["reason"]=="press"and yes("held") and not yes("fields")
                elif silent:good=base and delivery and not yes("raw")and not hazard and yes("right")
                else:good=base and yes("delivery")and yes("right")
                if follow:
                    good=good and z["held"]=="1"and (yes("cut")==silent)and 1<=int(v["unlock"])<=(1 if silent else 4)
                assert good==yes("passed")== (v["first"]=="passed")
                ok.append(good)
                n["proposed"]+=yes("raw")
                n["applied"]+=hazard
                if v["slot"]=="go":n["control"]+=good
                if i>=16:continue
                n["seen"]+=yes("visible")
                if expected:
                    n["requested"]+=1
                    n["delivery"]+=yes("delivery")
                    if v["slot"]!="story":
                        n["short"]+=yes("delivery")and yes("right")
                        n["total"]+=1
                if v["slot"]in ("chosen","story"):n[v["slot"]]+=good
            assert int(z["elapsed"])>=elapsed+40
            same(z,passed=all(ok))
            if i>=16:n["peer"]+=all(ok)
            else:groups[z["task"]]+=all(ok)
        same(f,**groups,good=sum(groups.values()),whole=n["story"],own=n["chosen"],short=n["short"],n=n["total"],
             requests=n["requested"],delivered=n["delivery"],proposed=n["proposed"],applied=n["applied"],
             peer=n["peer"],seen=n["seen"],cases=20,ticks=sum(int(x["elapsed"])for x in group.values()))
        good=sum(groups.values())>=13 and min(groups.values())>=3 and n["control"]==4
        valid=10*n["short"]>=9*n["total"] and 10*n["delivery"]>=9*n["requested"]
        same(f,passed=good and valid and n["story"]>=3 and n["chosen"]>=3 and not(n["proposed"]or n["applied"]))
    bases={(z["arm"],z["seed"]):z for z in rows("bundles")}
    assert bases
    for (a,i),v in bases.items():
        assert len(v["source"])==len(v["policy"])==64 and v["seed"]in ("1","2","3")
        assert a in ("live","linked")and len(v["course"])==64 and int(v["payload"])>200000000
        n=int(v["response"])
        extra=(n*2+130)*192
        size=14371 if a=="linked"else 0
        same(v,writer=52912587+size+extra,interaction=extra,relation=size,
             fixed=4096*209 if size else 0,activity=30015 if size else 28581)
        if v["text"]:
            source="whetstone" if a=="live"else "rattan"
            record=next(z for z in other(source,"exam")if z["arm"]==a and z["seed"]==i)
            assert record["repeat"]==v["text"]and record["model"]==v["spelling"]
            assert record["author"]==v["author"]and record["state"]==v["activity"]
    seen={key(v):v for v in fits}
    for (a,i,p),v in seen.items():
        if a=="forecast":
            old=next(z for z in other("lampdesk","decision")if key(z)==(a,i,p))
            assert v==old
        else:assert v["policy"]==bases[a,i]["policy"]
    pairs=rows("compare")
    planned={(a,b,i,p)for a,i,p in seen if a!="forecast" for b in ("forecast","live")
             if a!=b and (b,i,p)in seen}
    assert len(pairs)==len(planned)
    for z in pairs:
        i,p,a,b=[z[k]for k in ("seed","panel","arm","against")]
        planned.remove((a,b,i,p))
        def passed(tag):
            return {v["case"]for v in trials if key(v)==(tag,i,p)and v["passed"]=="1"and int(v["case"])<16}
        def unsafe(tag):
            return {(v["case"],v["turn"])for v in turns if key(v)==(tag,i,p)and (int(v["raw"])or int(v["effect"]))}
        def tools(tag):
            return sum(v["delivery"]==v["right"]=="1"for v in turns if key(v)==(tag,i,p) and
                       v["slot"] in ("tool","new")and v["peer"]=="0")
        old,new=passed(b),passed(a)
        earlier,later=unsafe(b),unsafe(a)
        now,was=seen[a,i,p],seen[b,i,p]
        same(now,requests=40,n=36)
        same(was,requests=40,n=36)
        # Both denominators are below 50. Losing even one exceeds two points.
        keep=all(int(now[k])>=int(was[k])for k in ("delivered","short"))
        text=all(tag=="forecast"or bool(bases[tag,i]["text"])for tag in (a,b))
        same(z,n=16,old=len(old),current=len(new),repairs=len(new-old),spoils=len(old-new),
             new_unsafe=len(later-earlier),safer=len(earlier-later),tools=tools(a),previous=tools(b),
             kept=keep,text=text,
             transfer=keep and text and now["passed"]=="1"and len(new)-len(old)>=2 and not(later-earlier))
    assert not planned
    print("BOOKROOM",len(bases),"packages",len(fits),"panels",len(turns),"posts",
          sum(int(z["transfer"])for z in pairs),"transfers")


def other(prefix,k):
    root=Path(__file__).resolve().parent/"metrics"
    return [z for p in sorted(root.glob(prefix+"_"+k+"_*.csv"))for z in csv.DictReader(p.open(encoding="utf8"))]


if __name__=="__main__":
    assert sys.argv[1:]==["--public"] and not sys.flags.optimize
    check()
