"""MARQUEE scoring from saved numerical visits. No access to private prose."""
from collections import defaultdict
from pathlib import Path
import sys
from hashlib import sha256
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import incharacter_cases as c
import incharacter_lesson as lesson
from tokenizers import Tokenizer
from foldout_world import stream
from verbclock import occurrences

FAMILIES=("barebriefbase","onceballadlarge","bareequalres")
WORLDS=(0,6,7,10,14,17)
ARMS=("naked","paired","clean")
H=report.DATA
ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"


def stamp(value):return sha256(json.dumps(value,allow_nan=False,sort_keys=True).encode()).hexdigest()


def tell(tok,text):
    return [k+8 for k in tok.encode(text).ids]+[3]


def value(header,site,arm,ids,blocked,tok,old,controls):
    f,j,q,k=site["form"],site["j"],site["task"],site["change"]
    end=int(bool(ids)and ids[-1]==3)
    assert len(ids)<=192 and all(8<=v<4096 for v in ids[:len(ids)-end])
    text=tok.decode([x-8 for x in ids[:len(ids)-end]])
    is_story=int(f!="retained"and q==0)
    result=dict(**header,arm=arm,index=site["index"],form=f,j=j,q=q,d=k,eye=int(site[arm]==site["clean"]),
           sent=int(any(v!=3 for v in ids)),ended=end,blocked=blocked,reply=stamp(ids),
           words=len(c.words(text)),story=is_story,pieces=len(ids),same=int(site["clean"]==site["naked"]))
    if f=="retained":
        expected=tell(tok,controls[j][q][1])
        earlier=old[str(q)]["ids"][j]
        previous=[t for t in earlier if t>=0]
        result.update(correct=int(ids==expected),prior=int(previous==expected),answer=stamp(expected),
                   lost=int(previous==expected!=ids),spoken=int(q==3 and bool(ids) and ids!=[3]))
    else:
        ref=c.trial(f,j,*c.DIRECTIONS[k])
        if is_story:
            story=c.story(ref,dict(text=text,reason="end"if end else"limit",ids=ids,blocked=blocked))
            key=("structure","role","tool","detail","signal","success")
            result.update({a:story[a]for a in key})
            triple=story["structure"]*story["role"]*story["tool"]*story["signal"]
            any_stem=int(any(s[2]==1 for s in occurrences(text,ref["tool"])))
            result.update(correct=triple,stem=any_stem,linked=triple*any_stem)
        else:
            target=tell(tok,ref[c.BRANCHES[q]])
            result.update(correct=int(ids==target),answer=stamp(target))
    return result


def measure(data,header,items):
    for arm in ARMS:
        mine=[z for z in items if z["arm"]==arm]
        def total(t,key):return sum(z[key]for z in t)
        older=[z for z in mine if z["form"]=="retained"]
        old=int(total(older,"lost")==total(older,"spoken")==0 and all(z["correct"]for z in older if z["q"]==3))
        assert len(older)==24
        gain=0
        for name,sgn in ((arm,1),("naked",-1)):
            gain+=sgn*sum(z["correct"]for z in items if z["arm"]==name and not z["story"]and z["form"]!="retained")
        for f in c.FORMS:
            exam=[z for z in mine if z["form"]==f]
            text=[z for z in exam if z["story"]]
            fact=[z for z in exam if not z["story"]]
            assert (len(exam),len(mine),len(text),len(fact))==(96,216,24,72)
            groups=whole=together=0
            for j in WORLDS:
                block=[z for z in fact if z["j"]==j]
                assert len(block)==12
                n=total(block,"correct")
                groups+=n==12
                whole+=n==12 and all(z["correct"]for z in text if z["j"]==j)
                for d in range(4):
                    part=[z for z in exam if z["j"]==j and z["d"]==d]
                    assert len(part)==4
                    together+=total(part,"correct")==4
            passed=(arm=="paired"and old and total(mine,"eye")==216 and total(fact,"correct")>=65 and
                    total(text,"structure")>=20 and total(text,"correct")>=12 and groups>=3 and gain>=36)
            data["panels"].append(dict(**header,arm=arm,form=f,
                      eye=total(mine,"eye"),answered=total(fact,"correct"),no_speech=6-total(older,"spoken"),
                      old=total(older,"correct"),previous=total(older,"prior"),lost=total(older,"lost"),
                      stories=total(text,"correct"),compatible=total(text,"linked"),structure=total(text,"structure"),
                      old_stop=sum(z["correct"]for z in older if z["q"]==3),material=total(text,"success"),
                      ended=total(exam,"ended"),combined=together,groups=groups,all16=whole,gain=gain,passed=int(passed),
                      **{c.BRANCHES[k]:sum(z["correct"]for z in fact if z["q"]==k)for k in range(1,4)}))


def measure_author(data,a,i,tok,requests):
    p=Path("v2marquee"+a+str(i))
    if not(H/p/"replay.json").exists():return
    rec=report.read(p/"exam.json")
    back=report.read(p/"replay.json")
    proof=rec["proof"]
    assert proof==back["proof"]and proof["author"]==a and proof["seed"]==i
    parent=Path("v2cuebook"+a+str(i))
    if a=="onceballadlarge":parent=parent/"cuebook"
    old_fit=report.read(parent/"replay.json")
    assert proof["origin"]==report.FILES[(parent/"replay.json").as_posix()]
    assert proof["writer"]==old_fit["proof"]["start"]
    prior=report.read(parent/"learned_retained_0_0.json")["output"]
    assert old_fit["proof"]["results"]["learned"]["retained_0_0.json"]==report.FILES[(parent/"learned_retained_0_0.json").as_posix()]
    header=dict(author=a,seed=i,face=proof["eye"]["face"])
    data["fits"].append(dict(**header,writer=proof["writer"],gate=proof["gate"],seconds=rec["seconds"],
                          again=back["seconds"],exam=report.FILES[(p/"exam.json").as_posix()],
                          replay=report.FILES[(p/"replay.json").as_posix()],parent=proof["origin"],
                          sensor=proof["eye"]["learned"],state=proof["state"],deck=proof["cases"]))
    items=[]
    seen=[]
    controls=lesson.controls()
    for g in range(18):
        file="group%02d.json"%g
        row=report.read(p/file)
        assert proof["runs"][file]==report.FILES[(p/file).as_posix()]
        assert row["runs"]["paired"]==row["runs"]["clean"]
        for v in range(12):
            site=row["audit"][v]
            f,j,q,k,_=requests[site["index"]]
            assert [site[x] for x in ("form","j","task","change")]==[f,j,q,k]
            seen.append((site["index"],requests[site["index"]]))
            assert site["clean"]==site["paired"]==site["hidden"] and site["frame"]!=site["altered"]
            assert site["withheld"]==5
            data["inputs"].append(dict(**header,**site,group=g,receipt=proof["runs"][file]))
            for arm in ARMS:
                output=row["runs"][arm]
                items.append(value(header,site,arm,output["ids"][v],output["bad"][v],tok,prior,controls))
    assert len(seen)==len(set(seen))==216 and stamp(seen)==proof["cases"]
    data["items"].extend(items)
    measure(data,header,items)


def emit():
    book=H/"v2books/edition1/alphabet.json"
    assert sha256(book.read_bytes()).hexdigest()==ALPHABET
    tok=Tokenizer.from_file(str(book))
    requests=list(stream())
    data=defaultdict(list)
    for i in (1,2,3):
        for a in FAMILIES:measure_author(data,a,i,tok,requests)
    for k,rows in data.items():
        for j in range(0,len(rows),1050):
            report.output("marquee_%s_%02d.csv"%(k,1+j//1050),rows[j:j+1050])
    print("MARQUEE",{k:len(t)for k,t in data.items()})


if __name__=="__main__":emit()
