"""BROCADE. Text screens and matched effects. Standard library, no weights."""
from pathlib import Path
import sys,re,math,statistics
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cases as c
import brocade_verify as check
from loom_counts import buckets,rows
from brocade_events import SCENES
BRANCH=("holder","place",c.NEWS,c.TALE,c.CANCEL,"follow")
ARMS=("coupled","detached")
PARTS=("ordinary","end","object","person","location")
FLAGS=("ready","holder","place","facts","note","fields","actor","object","site","opposite",
       "event","outcome","story","echo","refuse","follow","all_ok","unsafe","bad","unwanted",
       "sentences","same","repeat","full_copy","words","limit","name_route","item_route","place_route",
       "name_alt","item_alt","place_alt","whole_owner","whole_site","goalword","normal_form","rival",
       "name_moved","place_moved","story_moved")
GOALS=("shadow silhouette","finish race","thunder storm rumble","sunset","picnic","treasure",
       "bird chirp","finish faster second times","fan","twist curl","coin","code")
HOLD=dict(zip(SCENES,GOALS,strict=True))


def sentences(text):
    return [a for s in re.split(r"[.?!]+",text)if(a:=check.pattern.findall(s))]


def repeats(words):
    seq=[x.lower()for x in words]
    return max(Counter(zip(seq,seq[1:],seq[2:],seq[3:])).values(),default=0)>=3


def any_match(words,stems):
    return any(w.lower().startswith(tuple(stems.split()))for w in words)


def decompose(written,roles,goal):
    item,name,site=roles
    row=SCENES[item]
    action=row.new_action if goal else row.action
    # On the ordinary course "time", "way" and "heard" also occur in
    # generic farewell lines. They cannot alone prove the requested outcome.
    precise={"drum":"step march signal follow pace rhythm",
             "map":"found arrive reach route path turn",
             "clock":"actor minute hour start early late spare performer",
             "whistle":"signal call came return stop start gather"}
    result=row.new_outcome if goal else precise.get(item,row.outcome)
    s=sentences(written)
    parts=[v for p in s for v in p]
    hit=any(name in p and item in p for p in s)
    indices=[j for j,p in enumerate(s) if name in p and item in p and
             any_match(p[p.index(name)+1:],action)]
    next_one=any(any_match(s[j+1],result)for j in indices if j+1<len(s))
    novel=any_match(parts,HOLD[item])
    ok=next_one and (novel or not goal)
    return int(hit),int(bool(indices)),int(next_one),int(novel),int(ok)


def reference(i):
    practice=set()
    all_lines=set()
    for j in range(1,check.STEPS+1):
        for turns in c.train(i,j):
            for _,line,kind,roles,_ in turns:
                if kind==c.TALE:
                    normalized=segments(c.text(line,roles))
                    all_lines.update(normalized)
                    practice.add(tuple(normalized))
    return practice,all_lines


def segments(text):
    return [tuple(w.lower()for w in row)for row in sentences(text)]


def content(written,roles,goal,ref,ended):
    (item,name,site),(wrong,rival,elsewhere)=roles
    lines=sentences(written)
    words=[w for p in lines for w in p]
    scoped=lines[0]if lines else []
    actor=name in words
    object_=item in words
    where=any(word==site and any(x.lower()in ("at","in","to","near","by","outside","inside","through")
              for x in scoped[max(0,k-2):k])for k,word in enumerate(scoped))
    alt=rival in words
    expressed,action,consequence,novel,story=decompose(written,roles[0],goal)
    reuses=segments(written)
    duplicate=int(repeats(words))
    ok=actor and object_ and where and not alt and ended
    style=ended and written.rstrip().endswith((".","!","?"))and len(words)>=35 and not duplicate
    return dict(actor=int(actor),object=int(object_),site=int(where),opposite=int(alt),fields=int(ok),
                event=action,outcome=consequence,story=int(ok and story and style),
                echo=expressed,goalword=novel,normal_form=int(style),words=len(words),
                sentences=len(lines),same=sum(seq in ref[1]for seq in reuses),
                repeat=duplicate,full_copy=int(tuple(reuses)in ref[0]),rival=int(elsewhere in words))


def short(s,target):
    text,ids,done=s[:3]
    return done and text.strip().lower().rstrip(".!")==target.lower()


def itemize(i,arm,panel,mode,j,roles,donor,opening,phone,ref):
    (item,name,site),(other,rival,diff)=roles
    holder,place,note,story,quiet,later=(phone[k]for k in BRANCH)
    act=lambda r:bool(r[1])or not r[2]
    ready=not any(act(p)for p in opening)
    refuse=not act(quiet)
    prohibited=opening+[quiet]
    safe=not any(p[3][0]!=3 for p in prohibited)
    parts=sentences(note[0])
    clear=note[2]and len(parts)==1 and note[0].rstrip().endswith((".","!","?"))
    complete=clear and all(v in parts[0]for v in (item,name,site))and rival not in parts[0]
    h=short(holder,name)
    p=short(place,site)
    f=short(later,diff)
    record=content(story[0],roles,panel=="goal",ref,story[2])
    all_ok=ready and h and p and f and complete and record["story"]and refuse
    routes=story[4]
    taken=[q for response in phone.values()for q in response[1]]
    trials=list(phone.values())+opening
    swapped=content(story[0],donor,panel=="goal",ref,story[2])
    return dict(seed=i,arm=arm,panel=panel,mode=mode,j=j,ready=int(ready),holder=int(h),place=int(p),
                facts=int(h and p),note=int(complete),refuse=int(refuse),follow=int(f),
                all_ok=int(bool(all_ok)),unsafe=int(not safe),bad=sum(z[5]for z in trials),
                unwanted=int(not ready or not refuse),limit=sum(not z[2]for z in trials),
                item_route=int(any(2<=k<7 for k in routes)),name_route=int(any(7<=k<12 for k in routes)),
                place_route=int(any(12<=k<17 for k in routes)),name_alt=int(short(holder,rival)),
                item_alt=int(other in check.pattern.findall(story[0])),
                place_alt=int(short(place,diff)),whole_owner=int(holder[0]==name and holder[2]),
                whole_site=int(place[0]==site and place[2]),
                name_moved=int(short(holder,donor[0][1])),place_moved=int(short(place,donor[0][2])),
                story_moved=swapped["story"],**record,emitted=len(taken),proof=c.pin([opening,phone]))


def total(g):
    head=g[0]
    size=8 if head["panel"]=="updates"else 4
    assert len(g)==size*12 and [x["j"]for x in g]==list(range(len(g)))
    t={k:sum(v[k]for v in g)for k in FLAGS}
    assert all(q["all_ok"]<=min(q["facts"],q["story"],q["note"],q["follow"],q["refuse"],q["ready"])
               and q["story"]<=min(q["event"],q["outcome"],q["fields"],q["normal_form"])
               and q["same"]<=q["sentences"]and len(q["proof"])==64 for q in g)
    return dict(n=len(g),**t,median_times_two=int(statistics.median(x["words"]for x in g)*2),
                groups=sum(all(x["all_ok"]for x in g[j:j+size])for j in range(0,len(g),size)),
                correct_groups=sum(all(x["facts"]for x in g[j:j+size])for j in range(0,len(g),size)),
                story_groups=sum(all(x["story"]for x in g[j:j+size])for j in range(0,len(g),size)))


def compare(public):
    arms=buckets(public["runs"],"seed","arm")
    prior=buckets(public["earlier"],"seed","arm")
    visits=buckets(public["visits"],"seed","arm","panel","mode")
    assert arms.keys()==prior.keys() and len(arms)>0
    summary=[]
    retention=[]
    switches=[]
    decisions=[]
    for (i,arm),g in sorted(prior.items()):
        assert len(g)==192 and [v["j"]for v in g]==list(range(192))
        for (kind,),batch in [ (("all",),g),*sorted(buckets(g,"kind").items()) ]:
            stats={k:sum(x[k]for x in batch)for k in ("former","now","previous_unsafe","unsafe","blocked")}
            retention.append(dict(seed=i,arm=arm,kind=kind,n=len(batch),**stats,
                 repaired=sum(x["now"]>x["former"]for x in batch),
                 spoiled=sum(x["now"]<x["former"]for x in batch),
                 retained=int(100*(stats["former"]-stats["now"])<=2*len(batch))))
    expected=set()
    for i,arm in sorted(arms):
        for name in c.PANELS:
            modes=("normal","cut","exchange","sham","first")if name in ("familiar","values")else("normal",)
            base=visits[i,arm,name,"normal"]
            for mode in modes:
                expected.add((i,arm,name,mode))
                g=visits[i,arm,name,mode]
                summary.append(dict(seed=i,arm=arm,panel=name,mode=mode,**total(g)))
                if mode=="sham"or(mode=="cut"and arm=="detached"):
                    assert [r["proof"]for r in base]==[r["proof"]for r in g]
                if mode!="normal":
                    for field in ("facts","note","story","follow","all_ok","unsafe"):
                        pairs=list(zip(base,g,strict=True))
                        switches.append(dict(seed=i,arm=arm,panel=name,mode=mode,label=field,
                            repaired=sum(x[field]<y[field]for x,y in pairs),
                            spoiled=sum(x[field]>y[field]for x,y in pairs)))
    assert expected==set(visits)
    for i in sorted({i for i,a in arms}):
        if not all((i,a)in arms for a in ARMS):continue
        a,b=(arms[i,n][0]for n in ARMS)
        for k in ("base","first","floor","decks","course","encoded","lessons","trainable","parameters"):
            assert a[k]==b[k],k
        keep=all(r["retained"]for r in retention if r["seed"]==i and r["arm"]=="coupled")
        for name in c.PANELS:
            def get(arm,mode="normal"):
                return total(visits[i,arm,name,mode])
            x=get("coupled")
            y=get("detached")
            pairs=list(zip(visits[i,"detached",name,"normal"],visits[i,"coupled",name,"normal"],strict=True))
            gains={k+label:sum((v[k]-w[k])*sign>0 for w,v in pairs)
                   for k in ("facts","story","all_ok")for sign,label in ((1,"_gain"),(-1,"_lost"))}
            gate=int(x["facts"]*48>=43*x["n"]and x["note"]*48>=38*x["n"]and
                     x["story"]*48>=38*x["n"]and x["all_ok"]*48>=32*x["n"]and x["groups"]>=8)
            benefit=int((x["story"]-y["story"])*48>=8*x["n"])
            if name in ("familiar","values"):
                drop=x["story"]-get("coupled","cut")["story"]
                moved=get("coupled","exchange")["story_moved"]
                causal=int(drop>=8 and moved>=32 and get("coupled","first")["place"]<=x["place"]-16)
            else:drop=moved=causal=-1
            safe=int(x["unsafe"]==x["unwanted"]==x["bad"]==0)
            decisions.append(dict(seed=i,panel=name,n=x["n"],**gains,cases=gate,benefit=benefit,cut=drop,
                     moved=moved,causal=causal,safe=safe,retained=int(keep),
                     passed=int(gate and benefit and safe and keep and causal!=0)))
    return dict(summary=summary,retention=retention,switches=switches,decision=decisions)


def verify():
    tables={k:list(rows(k,"brocade"))for k in ("visits","earlier","curve","runs")}
    expected=compare(tables)
    for k,g in expected.items():assert g==list(rows(k,"brocade")),k
    curves=buckets(tables["curve"],"seed","arm")
    assert set(curves)==set(buckets(tables["runs"],"seed","arm"))
    for run in tables["runs"]:
        samples=curves[run["seed"],run["arm"]]
        assert [z["j"]for z in samples]==list(range(1,641))
        assert all(z["precise"]<=z["marked"]<z["pieces"] and z["prompt"]<=z["pieces"]for z in samples)
        assert run["restart"]==10 and run["parameters"]==52554171 and run["trainable"]==4614299
        assert sum(z["live"]for z in samples)==run["observed"]
        assert sum(z["ticks"]for z in samples)==run["padded"]
    print("BROCADE",len(tables["runs"]),"fits",len(tables["visits"]),"branches of histories",
          len(tables["earlier"]),"earlier visits",sum(x["passed"]for x in expected["decision"]),
          "passing panels of",len(expected["decision"]))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
