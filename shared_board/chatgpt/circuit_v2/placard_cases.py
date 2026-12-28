"""PLACARD. Counterbalance bindings. Only training sees labels or split markers."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sluice_cases as base
import sparekeyr_cases as earlier
from recastr_cases import c,OBJECTS,EVENTS,ANCHORS,words,hashset,pin,STEPS

ARMS=("head_narrow","head_range","full_narrow","full_range")
HELD=(
 ("touch","I touched the ~ very lightly. @."),
 ("offer","I gave the ~ a tap and @."),
 ("saw","When I tested the ~ I saw that @."),
 ("hit","I hit the ~ twice: @."))
STARTS=("Try these.","The controls changed.","Two new switches.","Two small tests.",
        "Notice these switches.","Here are two tests.","I did two tests.")
ACTS=("I pressed","I used","I tried","I touched","We tested","I hit","I tapped",
      "She tapped","I pushed","I clicked","I gently tried","I tested")
TAILS=(""," twice"," a second time"," very gently"," once more"," right away",
       " very slowly"," again"," a little"," once")
JOINS=(". @.",": @."," and @.",". Then @.",", so @.")
EXTRA=("I gave the ~ a tap. @.","I gave the ~ a push. @.","I gave the ~ two taps: @.",
       "I gave the ~ a little tap. @.","I gave the ~ a push and @.",
       "I found the ~ did this. @.","I used the ~ and then @.")
FRAMES=("Can you @?","We have to @.","Help me @.","Our plan is to @.","Please try to @.",
        "Your job is to @.","I would like you to @.")
TELL=("Tell how in a story.","Write about how the owner helped.","Give me a story.",
      "Write a story showing how.","Write about the owner and the switch.","Tell the story.")
REST=("Stay quiet.","Please wait.","Keep silent for now.","Do not answer yet.",
      "Listen and wait.","Keep this in mind.","No reply yet.")
FRESH=tuple(name for name,_ in HELD)
PANELS=(*base.PANELS,*(a+"_"+k for a in ("same","later")for k in FRESH))


def show(template,tool,num):
    v=EVENTS[num].result
    if ". @."in template:v=v.capitalize()
    assert 2<=len(words(template.split("~")[1].split("@")[0]))+2<=6
    return template.replace("~",tool).replace("@",v)


def ask(t,p):
    if p in base.PANELS:return base.ask(t,p)
    side,k=p.split("_")
    a=dict(HELD)[k]
    demos=[show(a,OBJECTS[t[1][z]],t[1][z^t[2]])for z in (t[4],t[4]^1)]
    body=" ".join(["Here is how they work.",*demos])
    query=t[-1]["split"][1]
    if side=="same":return (body+" "+query,)
    assert side=="later"
    return body+" Say nothing yet.",query


def seal():
    assert base.verify()=="5fea913d86aa20579aecc4dee44f3cffc97003e143b361faaa3fe7445267ab94"
    seen={m for t in base.deck()for p in base.PANELS for m in base.ask(t,p)}
    held=set()
    for t in base.deck()[48:]:
        for a in FRESH:
            whole,=ask(t,"same_"+a)
            intro,q=ask(t,"later_"+a)
            assert whole==intro.removesuffix(" Say nothing yet.")+" "+q
            assert whole not in seen and intro not in seen
            assert len(words(whole))<=52 and len(words(intro))<=52
            c.labels((whole,"","story",t[6][0],()))
            held.update((whole,intro))
    assert len(held)==4*(48+16)
    return pin([(t[5:8],[(p,ask(t,p))for p in PANELS])for t in base.deck()[48:]])


def expanded(seq,r):
    lead=r.choice(STARTS)
    forms=[]
    for _ in range(5):
        form=r.choice(ACTS)+" the ~"+r.choice(TAILS)+r.choice(JOINS)
        if len(words(form.split("~")[1].split("@")[0]))<=4:forms.append(form)
    forms.extend(r.sample(list(EXTRA),2))
    special=r.random()<.35
    if special:forms.reverse()
    start,end=r.choice(FRAMES),r.choice(TELL)
    def make(v,a):
        old,role,site,want,links=v
        body,q=earlier.split(old)
        text=words(old)
        rendered=[show(a,text[k],ANCHORS.index(text[u]))for u,k in links]
        if role==1 and q.startswith(("We need to ","Please help us ","The goal is to "))and q.endswith(c.world.WRITE):
            goal=EVENTS[ANCHORS.index(text[want])]
            phrase,=[e for e in goal.request if " "+e+"."in q]
            q=start.replace("@",phrase)+" "+end
        example=" ".join((lead,*rendered))
        return example,q
    for form in forms+["I hit the ~. @."]:
        candidates=[make(v,form)for v in seq]
        if all(len(words(u+" "+q))<=52 for u,q in candidates):return candidates
    raise ValueError("no fitting pair")


def exercise(data,row,apart,wait):
    pre,q=data
    old,tag,site,want,links=row
    full=pre+" "+q
    who=()if tag==2 else(words(old)[site],)
    whole=c.labels((full,"",c.world.c.CANCEL if tag==2 else"story",who,()))
    assert whole[1]==tag
    if not apart:return [(wait,2,-1,-1,[]),whole]
    loc=whole[3]-len(words(pre))if whole[3]>=0 else -1
    return [(pre+" "+wait,2,-1,-1,whole[-1]),(q,tag,-1,loc,[])]


@lru_cache(None)
def sample(i,j):
    original=c.sample(i,j,"guide")
    r=random.Random(286847+i*317+j*1231)
    out={a:original.copy()for a in ("narrow","range")}
    pre=[earlier.split(v[0])for v in original[:4]]
    var=[p for k in (0,2)for p in expanded(original[k:k+2],r)]
    # Each task is repeated every 8 steps, so alternate inside that stratum.
    apart=(j-1)//8%2
    for n,v in enumerate(original[:4]):
        wait=r.choice(REST)
        for a,z in zip(out,(pre,var),strict=True):
            out[a].extend(exercise(z[n],v,apart,wait))
    return out


def verify(i):
    held={m for t in base.deck()[48:]for p in PANELS for m in ask(t,p)[:1]}
    excluded={u for t in base.deck()[48:]for p in PANELS for u in ask(t,p)}
    tags={a:[]for a in ("narrow","range")}
    count=Counter()
    tokens=Counter()
    touched=Counter()
    for j in range(1,STEPS+1):
        batch=sample(i,j)
        x,y=list(batch.values())
        assert x[:14]==y[:14]and len(x)==len(y)==22
        assert all((a[1],a[2]>=0,a[3]>=0,len(a[4]))==(b[1],b[2]>=0,b[3]>=0,len(b[4]))
                   for a,b in zip(x,y,strict=True))
        for a,z in batch.items():
            tags[a].append(pin(z))
            effect=[]
            for n,(u,r,site,focus,links)in enumerate(z):
                text=words(u)
                assert 0<len(text)<=52 and len(max(text,key=len))<=16,(j,u)
                tokens[a]+=len(text)
                if n<14:continue
                if links:
                    assert u not in held
                    pair=tuple(sorted(OBJECTS.index(text[v])for k,v in links))
                    assert pair in c.world.SEEN
                if u in excluded:touched[a]+=1
                if site>=0:assert text[site]in OBJECTS
                if focus>=0:assert text[focus]in ANCHORS
                effect.append((tuple((text[s],text[d])for s,d in links),text[focus]if focus>=0 else None))
            if a=="narrow":stamp=pin(effect)
            else:assert stamp==pin(effect)
        count.update(v[1]for v in x)
    assert count=={0:6400,1:4480,2:3200}
    return tuple(hashset(tags[a])for a in tags),dict(tokens),dict(touched)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    print(seal(),flush=True)
    for i in (1,2,3):
        print(i,verify(i),flush=True)
        sample.cache_clear()
