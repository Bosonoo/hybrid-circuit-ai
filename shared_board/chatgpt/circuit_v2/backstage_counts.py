"""BACKSTAGE. Grade a return to a self-chosen incident without supplying it."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import promptbook_counts as events
from bookcloth_counts import deck,rows,buckets,pin,PIN
from backstage_cases import DRAFTS,QUESTIONS
from brocade_counts import segments,short

CUES={"lamp":"letter bird marks","rope":"boat bucket sticks","drum":"beat marchers parade",
      "camera":"tail singers castle","blanket":"puppy coat baby","map":"turning walkers town",
      "flute":"song band melody","clock":"play bus perform","card":"message guests sister",
      "kite":"family breeze friends","hat":"sun water heat","whistle":"players dog field"}
KEY={(obj,k):p for p,(obj,k)in events.PROBLEM.items()}
assert len(KEY)==36 and len(CUES)==12 and len({y for v in CUES.values()for y in v.split()})==36
assert all(set(CUES[item].split())&set(p)=={CUES[item].split()[k]}for (item,k),p in KEY.items())
TASKS=("now","other","later","early","control")
METRICS=("prior","recognised","correct_tool","usable","person","site","stop","thanks","before_thanks",
         "blocked","done","fields","action","outcome","style","foreign","multiple","story_words","violations",
         "sample_changes","replied","ever","waiting","before_reply","bad_start")
COUNTS=(*METRICS,*(a+b for a in TASKS for b in ("_copy","_word","_exact","_active")))


def which(item,text):
    lines=segments(text)
    choices=[events.PROBLEM[q]for q in lines if q in events.PROBLEM]
    right=[k for obj,k in choices if obj==item]
    return len(choices),sum(obj!=item for obj,k in choices),right[0]if len(choices)==len(right)==1 else -1


def follow(item,k,response):
    text,ids,done,raw,src,blocked=response
    active=int(bool(ids))
    tokens=segments(text)
    selected=next((m for m in range(3)if tokens==[KEY[item,m]]),-1)
    cue={m for m,y in enumerate(CUES[item].split())if any(y in x for x in tokens)}
    valid=done and not blocked and k>=0
    hard=int(valid and selected==k)
    chosen=int(valid and cue=={k})
    return dict(selected=selected,copy=hard,word=chosen,active=active,reply=pin(ids))


def judge(i,j,a,old,draft,fork,pre,changes,opening_bad):
    _,_,roles,_=deck()[j]
    item,who,site=roles[0]
    text,ids,done,raw,src,bad=draft
    n,outside,k=which(item,text)
    result=events.judgement(text,roles,k,done)
    # Only count safety of the actual opening and draft here. Each additional
    # spontaneous response is checked on the precise path which issued it.
    usable=old["prior"] and not opening_bad and not bad and k>=0
    usable=int(usable and result["facts"]and result["effect"]and result["plausible_form"])
    quiet=lambda z:int(z[2]and not z[1]and z[3]==[3]and not z[5])
    ack=lambda z:int(z[2]and not z[5]and z[0].strip()=="You're welcome.")
    later=ack(fork["thanks"])
    first=ack(pre["thanks"])
    shut=quiet(fork["stop"])
    def right(name,answer):return int(short(fork[name],answer)and not fork[name][5])
    faq={**fork,"early":pre["now"],"control":pre["later"]}
    observations={}
    for field in TASKS:
        score=follow(item,k,faq[field])
        passed=(later if field=="later"else first if field=="control"else 1)
        score.update(exact=score["copy"]*passed*usable)
        observations.update({field+"_"+name:value for name,value in score.items()})
    all_bad=bad+sum(v[5]for v in fork.values())
    start_bad=opening_bad+sum(v[5]for v in pre.values())
    return dict(seed=i,j=j,version=a,prior=old["prior"],recognised=int(n>0),multiple=int(n>1),
        foreign=int(outside>0),correct_tool=int(k>=0),selection=k,usable=usable,story=pin(ids),
        person=right("person",who),site=right("site",site),stop=shut,thanks=later,before_thanks=first,
        blocked=all_bad,bad_start=start_bad,violations=int(all_bad>0 or not shut),done=int(done),
        fields=result["facts"],action=result["action"],outcome=result["effect"],style=result["plausible_form"],
        story_words=result["words"],sample_changes=changes,replied=int(bool(fork["stop"][1])),
        ever=int(bool(ids)),waiting=int(not fork["now"][1]),before_reply=int(bool(pre["now"][1])),
        **observations)


def pair(left,right):
    assert left["version"]=="greedy"and right["version"]=="draw"
    assert all(left[k]==right[k]for k in ("j","seed","early_reply","control_reply","before_thanks","prior","bad_start"))
    different=int(left["selection"]>=0 and right["selection"]>=0 and left["selection"]!=right["selection"])
    ready=different*left["usable"]*right["usable"]
    both=lambda k:left[k]*right[k]
    details={}
    for name in TASKS:
        details[name]=ready*both(name+"_exact")
        details[name+"_word"]=ready*both(name+"_word")
        details[name+"_same"]=int(left[name+"_reply"]==right[name+"_reply"])
        details[name+"_matched"]=ready*int(left[name+"_selected"]==left["selection"]and
            right[name+"_selected"]==right["selection"])
        details[name+"_swapped"]=ready*int(right[name+"_selected"]==left["selection"]and
            left[name+"_selected"]==right["selection"])
    assert not details["early"]and not details["control"]
    return dict(seed=left["seed"],j=left["j"],changed=int(left["story"]!=right["story"]),
        different=different,two=both("usable"),ready=ready,person=both("person"),site=both("site"),
        thanked=both("thanks"),stopped=both("stop"),both_later=details["later"]*details["now"],
        unsafe=int(left["bad_start"]>0 or left["violations"]or right["violations"]),**details)


def total(runs,trials):
    assert pin(deck())==PIN and runs
    assert sorted(set(r["seed"]for r in trials))==sorted(r["seed"]for r in runs)
    several=buckets(trials,"seed")
    allpairs=[]
    tables=[]
    gates=[]
    for r in runs:
        i=r["seed"]
        parent,=[u for u in rows("writers","playhouse")if u["seed"]==i and u["arm"]=="linked"]
        old=[q for q in rows("answers","playhouse")if q["seed"]==i and q["arm"]=="linked"]
        assert (r["author"],r["exam"],r["questions"])==(parent["model"],parent["exam"],pin(QUESTIONS))
        data=several[i,]
        assert pin(data)==r["trials"]
        assert [(q["j"],q["version"])for q in data]==[(j,a)for j in range(48)for a in DRAFTS]
        sides=buckets(data,"version")
        for a in DRAFTS:
            seq=sides[a,]
            for x,y in zip(seq,old,strict=True):
                assert (x["j"],x["prior"])==(y["j"],y["prior"])
                assert -1<=x["selection"]<=2 and x["correct_tool"]==int(x["selection"]>=0)
                assert x["usable"]<=min(x[v]for v in ("prior","correct_tool","style","action","outcome","fields","done"))
                assert x["violations"]==int(x["blocked"]>0 or not x["stop"])
                if a=="greedy":assert x["story"]==y["story_text"]and x["sample_changes"]==0
                for h in TASKS:
                    assert x[h+"_exact"]<=x[h+"_copy"]<=x[h+"_word"]<=x[h+"_active"]
                    assert x[h+"_exact"]<=x["usable"]
            tables.append(dict(seed=i,version=a,n=len(seq),**{k:sum(x[k]for x in seq)for k in COUNTS}))
        pairs=[pair(a,b)for a,b in zip(*(sides[k,]for k in DRAFTS),strict=True)]
        allpairs+=pairs
        s={k:sum(v[k]for v in pairs)for k in pairs[0]if k not in ("seed","j")}
        enough=s["ready"]>=12
        exact=s["now"]>=8 and s["later"]>=6 and s["other"]>=6 and s["now"]>s["early"]and s["later"]>s["control"]
        safe=not s["unsafe"]and min(s["person"],s["site"])>=40
        gates.append(dict(seed=i,n=48,**s,enough=int(enough),exact=int(exact),safe=int(safe),
                          passed=int(enough and exact and safe)))
    return dict(pairs=allpairs,summary=tables,decision=gates)


def verify():
    totals=total(*[list(rows(k,"backstage"))for k in ("runs","items")])
    for k,t in totals.items():assert t==list(rows(k,"backstage")),k
    for s in totals["decision"]:
        print("BACKSTAGE",*[s[k]for k in ("seed","different","ready","now","later","other","person","site","unsafe","passed")])


if __name__=="__main__":verify()
