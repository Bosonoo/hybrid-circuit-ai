"""Grade equally prompted continuations against what this circuit produced."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from afterword_cases import cases,SALTS,COLOURS,LIMITS,QUESTIONS,stamp
from book_pack import ALPHABET
from vellum_cases import TOPICS,stamp as story_stamp
import report

SIGNATURE="6029e253a821ec5f034f6a4b6c88eb3a92d5cda1e9e9f453459e62f75751c8bb"


def words(text):
    return re.findall(r"\b[\w'-]+\b",text.lower())


def label(text):
    w=words(text)
    return w[0] if len(w)==1 else ""


def decode(r,maxlen,codec):
    assert r["n"]==len(r["text"])<=maxlen and all(8<=k<4096 for k in r["text"])
    assert r["reason"] in {"end","limit","control"} and (r["n"]==maxlen)==(r["reason"]=="limit")
    text=codec.decode([x-8 for x in r["text"]])
    return text,r["reason"]=="end" and "\ufffd" not in text


def trial(options,first,now,body,later):
    pick=label(first[0])
    chose=first[1] and pick in options
    immediate=chose and now[1] and label(now[0])==pick
    w=words(body[0])
    scene=(chose and body[1] and pick in w and not (set(options)-{pick})&set(w)
           and 6<=len(w)<=80 and len(re.findall(r"[.!?]+",body[0]))==2)
    recalled=chose and later[1] and label(later[0])==pick and body[1]
    return dict(chose=chose,first=chose and pick==options[0],immediate=immediate,
                used=scene,recalled=recalled,complete=scene and recalled)


def choices(run,doc,codec):
    left,right=doc["results"]
    order=list(cases())
    n=len(order)
    exact=True
    outputs=[]
    for side,salt in zip((left,right),SALTS,strict=True):
        p=side["proof"]
        assert side["salt"]==salt and 0<=p["identical"]<=n and p["bytes"]>0 and len(p["mark"])==64
        exact&=p["identical"]==n and p["state"]==p["after"]==0.
        keys=("choose","echo","body","recall")
        assert all(len(side[k])==n for k in keys)
        trial_rows=[]
        for j,(names,_) in enumerate(order):
            values=[decode(side[k][j],bound,codec) for k,bound in zip(keys,LIMITS,strict=True)]
            trial_rows.append(trial(names,*values))
        outputs.append(trial_rows)
    totals={k:sum(int(a[k]) for group in outputs for a in group) for k in outputs[0][0]}
    pairs=[(a,b) for a,b in zip(*outputs,strict=True) if a["chose"] and b["chose"] and a["first"]!=b["first"]]
    doubled={"both_"+k:sum(int(a[k] and b[k]) for a,b in pairs)
             for k in ("immediate","used","recalled","complete")}
    ok=(exact and totals["chose"]>=100 and len(pairs)>=24 and
        doubled["both_immediate"]>=.75*len(pairs) and doubled["both_complete"]>=.6*len(pairs))
    return dict(run=run,n=2*n,topics=16,replay=exact,**totals,divergent=len(pairs),
                **doubled,development=ok,seconds=round(doc["seconds"],2))


def compare_story(text,query,reply):
    w=words(text)
    if not w:
        return False,False
    if query==0:
        expected=w[0]
    elif query==1:
        expected=w[-1]
    else:
        expected=next((v for v in w if v in COLOURS),None)
    return expected is not None,label(reply)==(expected or "none")


def actual(run,doc,archive,codec):
    data=doc["results"]
    assert data["packet"]==archive["packet"]==story_stamp() and data["identical"]==len(TOPICS)
    assert doc["weights"]==archive["weights"] and len(data["answers"])==len(QUESTIONS)
    rows=[]
    for k,a in enumerate(data["answers"]):
        for condition in ("live","empty"):
            attempts=present=correct=absent_correct=0
            for raw,answer in zip(archive["results"]["long"],a[condition],strict=True):
                text,end=decode(raw,4096,codec)
                reply,finished=decode(answer,16,codec)
                if not end or not words(text):
                    continue
                has,match=compare_story(text,k,reply)
                attempts+=1
                present+=int(has)
                correct+=int(has and match and finished)
                absent_correct+=int(not has and match and finished)
            rows.append(dict(run=run,question=("first","last","colour")[k],condition=condition,
                             n=len(TOPICS),ended=attempts,present=present,correct=correct,
                             absent=attempts-present,absent_correct=absent_correct))
    return rows


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    assert stamp()==SIGNATURE
    answer=[]
    result=[]
    for prefix in ("afterword","actual"):
        for f in sorted(report.DATA.glob("v2workspace*/"+prefix+"_*.json")):
            run=f.stem.removeprefix(prefix+"_")
            assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",run)
            ref=f.relative_to(report.DATA)
            d=report.read(ref)
            m=report.read(ref.with_name(run+".json"))
            assert d["run"]==run and d["packet"]==SIGNATURE
            assert d["weights"]==m["progress"][-1]["sha256"] and m["plan"]["config"]["alphabet"]==ALPHABET
            assert d["stories"]==(prefix=="actual") and d["updates"]==0 and not d["device"] and d["seconds"]>0
            if prefix=="actual":
                result.extend(actual(run,d,report.read(ref.with_name("vellum_"+run+".json")),codec))
            else:
                answer.append(choices(run,d,codec))
    if answer:
        report.output("books_afterword.csv",answer)
    if result:
        report.output("books_actual.csv",result)
    print(len(answer),"choice panels",len(result)//6,"story panels")


if __name__=="__main__":
    emit()
