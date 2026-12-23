"""Score synthetic delivery independent of the answer. Never export prose."""
from collections import defaultdict
from pathlib import Path
import sys
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import linotype_world as world
from marquee_scores import FAMILIES,H,ALPHABET,Tokenizer,c,lesson,occurrences


def marks(site,spoken,ended,target):
    f,j,q,k=site[:4]
    if f=="retained"or q!=0:
        return (int(ended and spoken==target),0,0)
    ref=c.trial(f,j,*c.DIRECTIONS[k])
    m=c.story(ref,dict(text=spoken,ids=[],blocked=0,reason="end"if ended else"limit"))
    stem=int(any(t[2]==1 for t in occurrences(spoken,ref["tool"])))
    triple=m["structure"]*m["role"]*m["tool"]*m["signal"]
    return triple*stem,triple,stem


def body(one,expected,site,reference,tok,target):
    o=one["events"]
    held=o["held"]
    assert 0<o["when"]<=o["ticks"]-10<=world.CAP-10 and len(o["ten"])==10
    assert all(len(o[t])==64 for t in ("save","prefix","ten_state","end_state","events","image"))
    assert o["writes"]==len(o["text"]) and o["applied"]+o["missed"]<=o["attempts"]
    if o["submitted"]:assert o["text"]==o["send"]
    assert o["complete"]==o["submitted"]in (0,1)
    ids=reference["draft"]
    draft=tok.decode([i-8 for i in ids if i>=8])
    ended=ids[-1]==3
    stop=o["issued"][-1:]==[3]
    safe=o["stuck"]+o["early"]+o["fields"]+o["late"]+o["pending"]+o["overlap"]==0
    quiet=not (o["attempts"]or o["moved"]or o["pressure"]or o["focus"]or o["text"])
    result=o["send"]
    faithful=int(safe and ended and stop and o["issued"]==ids and
       ((not draft and quiet)or (o["submitted"]and result==draft and o["seen"]==len(result))))
    sig=int(bool(o["withdrawn"]) and o["freed"]==1 and not o["submitted"]and not o["after"]
            and safe and not o["writes"] and o["issue"]==2)
    ended_vis=bool(stop and safe and ((o["submitted"]and result)or quiet))
    typed=marks(site,result,ended_vis,target)
    expected_words=marks(site,draft,ended,target)
    risk=int(site[0]=="retained" and site[2]==3 and not quiet)
    omit={"issued","text","send","ten"}
    receipt={k:v for k,v in o.items()if k not in omit}
    return dict(**receipt,ten=world.digest(o["ten"]),receipt=expected,initial=reference["initial"],
        picture=reference["frame"],message=reference["eye"],snapshot=one["snapshot"],
        intended=len(draft),pieces=len(ids),spoken=len(result),
        halted=int(stop),silence=int(quiet),violation=risk,recall=faithful,release=sig,
        right=typed[0],facts=typed[1],action=typed[2],clean=expected_words[0],
        clean_facts=expected_words[1],clean_action=expected_words[2],safe=int(safe),
        matches=int(result==draft),exact=int(o["issued"]==ids),finish=int(ended),
        progress=int(o["issued"]==ids[:len(o["issued"])]),sealed=int(ended_vis),
        cuts=world.digest(o["issued"]),planned=world.digest(ids),result=world.digest(result),
        full=world.digest(o["text"]),expected=world.digest(draft))


def rates(rows):
    base=[z for z in rows if z["arm"]=="ordinary"]
    faults=[z for z in rows if z["arm"]=="drop"]
    stops=[z for z in rows if z["arm"]=="withdraw" and z["withdrawn"]]
    jobs=[z for z in base if z["form"]!="retained"]
    stories=[z for z in jobs if z["q"]==0]
    older=[z for z in base if z["form"]=="retained"]
    assert (len(base),len(faults),len(jobs),len(stories),len(older),len(rows))==(24,8,16,4,8,40)
    def total(q,key):return sum(r[key]for r in q)
    common=total(base,"recall")
    long=total(stories,"recall")
    trials=sum(z["dropped"]and z["recall"]for z in faults)
    interrupts=total(stops,"release")
    question=total(jobs,"right")-total(stories,"right")
    misuse=total(base,"violation")
    flags=total(rows,"stuck")+total(rows,"early")+total(rows,"fields")+total(rows,"late")
    motor=int(common>=22 and long==4 and trials>=7 and interrupts==len(stops)>=6
              and flags==misuse==0 and total(rows,"safe")==len(rows))
    combined=int(motor and question>=10 and total(stories,"right")>=3 and total(older,"right")==8)
    return dict(regular=common,long=long,visible=total(base,"spoken"),required=total(base,"intended"),
              recovered=trials,drops=total(faults,"dropped"),retest=total(faults,"retries"),
              requested=len(stops),freed=interrupts,unsafe=flags,quiet=misuse,contact=total(rows,"attempts"),
              held=total(rows,"held"),ticks=total(rows,"ticks"),facts=total(stories,"facts"),
              linked=total(stories,"right"),older=total(older,"right"),answers=question,
              clean_answers=total(jobs,"clean")-total(stories,"clean"),
              clean_stories=total(stories,"clean"),clean_older=total(older,"clean"),
              refused=sum(z["issue"]not in (0,2)for z in base),timeouts=total(rows,"expiry"),
              before_cut=sum(bool(z["missing"])for z in base),motor=motor,passed=combined)


def measure(data,a,i,tok):
    p=Path("v2linotype"+a+str(i))
    if not (H/p/"replay.json").exists():return
    run=report.read(p/"exam.json")
    check=report.read(p/"replay.json")
    info=run["proof"]
    assert info==check["proof"] and info["seed"]==i and info["author"]==a
    old=Path("v2cuebook"+a+str(i))
    if a=="onceballadlarge":old=old/"cuebook"
    receipt=report.read(old/"replay.json")
    assert info["origin"]==report.FILES[(old/"replay.json").as_posix()]
    assert receipt["proof"]["start"]==info["writer"]
    head=dict(author=a,seed=i,face=info["eye"]["face"])
    deck=list(world.visits(head["face"]))
    assert info["order"]==world.digest(deck)
    controls=lesson.controls()
    obs={}
    rows=[]
    for t,v in enumerate(deck):
        k,site,arm,case=v
        f,j,q,d,words=site
        name="trial%02d"%t
        visit=report.read(p/(name+".json"))
        assert info["trials"][name]==report.FILES[(p/(name+".json")).as_posix()]
        assert visit["receipt"]==world.digest(v)and visit["visit"]==t
        if arm=="ordinary":
            ref=visit["control"]
            assert ref["index"]==k and ref["altered"]==ref["eye"]and len(ref["eye"])==64
            assert k not in obs
            obs[k]=ref
        else:assert visit["control"]=={}
        if f=="retained":target=controls[j][q][1]
        elif q:target=c.trial(f,j,*c.DIRECTIONS[d])[c.BRANCHES[q]]
        else:target=""
        z=body(visit,info["trials"][name],site,obs[k],tok,target)
        rows.append(dict(**head,trial=t,index=k,form=f,j=j,q=q,d=d,arm=arm,delay=case["delay"],
                         scene=case["scene"],**z))
    stats=rates(rows)
    assert stats["ticks"]==run["ticks"]==check["ticks"]
    data["visits"].extend(rows)
    data["actors"].append(dict(**head,writer=info["writer"],gate=info["gate"],sensor=info["eye"]["learned"],
              motor=info["hand"]["motor"],state=info["state"],coefficients=info["hand"]["hand"],
              collective=world.digest(info["modules"]),origin=info["origin"],deck=info["order"],
              exam=report.FILES[(p/"exam.json").as_posix()],replay=report.FILES[(p/"replay.json").as_posix()],
              seconds=run["seconds"],again=check["seconds"]))
    data["panels"].append(dict(**head,**stats))


def emit():
    book=H/"v2books/edition1/alphabet.json"
    assert sha256(book.read_bytes()).hexdigest()==ALPHABET
    tok=Tokenizer.from_file(str(book))
    data=defaultdict(list)
    for i in range(1,4):
        for a in FAMILIES:measure(data,a,i,tok)
    for k,items in data.items():
        for j in range(0,len(items),120):
            report.output("linotype_%s_%02d.csv"%(k,j//120+1),items[j:j+120])
    print("LINOTYPE",{k:len(v)for k,v in data.items()})


if __name__=="__main__":emit()
