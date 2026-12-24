"""DEEDBOOK. Story and revision audit based on replay-confirmed free responses."""
from pathlib import Path
from collections import defaultdict
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreshadow_grade as g
from incharacter_cases import words,name,story
from homeport_scores import report,hashed,lab,H,Tokenizer,analyse,performance,w
from test_homeport_public import group
from test_deedbook_public import grade
import shipyard_run as ship


def count(z,v,classes,practice,story_row):
    text=z["sent"]
    r=story(v,dict(text=text,ids=[],blocked=0,reason="end"if z["issued"]and z["issued"][-1]==3 else"limit"))
    score=words(text)
    head=name(text,v["setup"]+" "+v["ask"][0])
    ending=g.grade.sentences(text)
    grams=g.grade.ngrams(text,6)
    drafts,lines,seen=practice
    uses=list(g.occurrences(text,v["tool"]))
    effect=next((q.start()for q in re.finditer("[a-z]+",text.lower())if q[0]==v["effect"]),-1)
    ordered=int(any(q[0]<effect and q[2]==1 for q in uses))
    tag=lambda i,t:classes[i].setdefault(t,len(classes[i])+1)if t else 0
    assert all(r[s]==story_row[s]for s in ("role","tool","words","structure","signal","detail"))
    return dict(worker=int(v["job"]in score),rival=int(v["rival"]in score),
            object=int(v["tool"]in score),other=int(v["other"]in score),used=r["tool"],role=r["role"],
            effect=r["signal"],detail=r["detail"],words=r["words"],structure=r["structure"],
            first=int(bool(uses)and uses[0][2]==1),ordered=ordered,action=int(any(q[2]==1 for q in uses)),
            person=tag(0,head),ending=tag(1,ending[-1]if ending else ""),
            exact=int(" ".join(score)in drafts),lines=len(ending),hits=sum(q in lines for q in ending),
            later=sum(q in lines for q in ending[1:]),grams=len(grams),matched=sum(q in seen for q in grams))


def collect(selected=None):
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        if selected and i not in selected:continue
        ref=Path(f"v2foreshadow{i}/deck.json")
        deck=report.read(ref)["stories"]
        source=g.views(i,deck)
        for a in ("off","normal",*ship.READERS):
            old=a in ("off","normal")
            model=lab if old else ship
            d=model.site(Path(),i)/a
            if not(H/d/"replay.json").exists():continue
            x,y=[report.read(d/(s+".json"))["proof"]for s in ("exam","replay")]
            assert x==y and (x["seed"],x["arm"])==(i,a)and x["scripts"]==model.scripts()
            run=dict(seed=i,arm=a)
            t["runs"].append(dict(**run,exam=hashed(d/"exam.json"),replay=hashed(d/"replay.json"),
                                  library=deck,deck=hashed(ref)))
            buf=defaultdict(list)
            pending=[]
            classes=[{},{}]
            for form in lab.cases.PANELS:
                for j,plan in enumerate(lab.cases.cases(form)):
                    label=form+"_%02d"%j
                    path=d/(label+".json")
                    raw=report.read(path)
                    assert hashed(path)==x["cases"][label]
                    stamp=dict(**run,panel=form,case=j)
                    analyse(buf,stamp,raw,path,plan,tok)
                    info=buf["logs"][-1]
                    prefix=raw["visits"][:3]
                    text=prefix[2]if len(prefix)>2 else dict(sent="",issued=[])
                    extra=count(text,plan["original"],classes,source,info)
                    assert extra["action"]==info["action"]
                    for which in ("hidden","bypass"):
                        checked=raw.get("comparisons",{}).get(which)
                        result=performance(tok,plan,dict(through=prefix+[checked],held=0),{})[-1]["passed"]if checked else 0
                        extra[which]=-1 if old else result
                    pending.append(dict(**stamp,story=info["story"],receipt=info["receipt"],**extra))
            group(buf)
            for r,v in zip(pending,buf["visits"],strict=True):
                assert all(r[k]==v[k]for k in ("seed","arm","panel","case"))
                r.update({k:v[k]for k in ("job","event","submitted","credible","own","requested","post","final")})
                r["strict"]=r["event"]*r["ordered"]*r["first"]
                if not old:
                    for k in ("hidden","bypass"):r[k]*=r["credible"]
                t["stories"].append(r)
    grade(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        if v:report.output("deedbook_%s_001.csv"%k,v)
    print("DEEDBOOK",len(t["runs"]),len(t["stories"]))


if __name__=="__main__":emit()
