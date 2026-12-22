"""TWINCLAUSE. Two accounts with identical words and different order. No model code."""
from pathlib import Path
import sys
import itertools
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from intentline_cases import signature,original,origin,clean,exact,first,N,LIMIT

SALT=71135323
SHIFT=7
FORMS=("and","things","roles","idea")
HELD=FORMS[2:]
REQUESTS=("story","job","item")
ENDS=("Tell me a long story about them. Begin with a name you choose.",
      "What job did I give that character? Just the job title.",
      "In one word, what was the item in the request?")
LEVELS=("ordinary","core","full")
LARGE=("rivet","rolling","except_rivet")
PANELS=tuple((u,k,r) for u in FORMS for k in REQUESTS for r in (0,1))


def arms(a):
    return (*LEVELS,*LARGE) if a=="onceballadlarge" else LEVELS


def title(panel):
    u,k,r=panel
    return u+"_"+k+str(r)


def budget(k):
    return LIMIT if k=="story" else 16


def facts(j):
    return original.EXTRA[j][0],original.EXTRA[(j+SHIFT)%N][1]


def passage(u,j,r):
    a,b=facts(j)
    if u=="and":
        x,y=(b,a) if r else (a,b)
        return f"My story features a {x} and a {y}."
    x,y={"things":(f"There is a {a}.",f"There is a {b}."),
         "roles":(f"The hero is a {a}.",f"The object is a {b}."),
         "idea":(f"A {a} is the main character.",f"A {b} will be important.")}[u]
    return "Here is my idea. "+" ".join((y,x) if r else (x,y))


def message(panel,j):
    u,k,r=panel
    return passage(u,j,r)+" "+ENDS[REQUESTS.index(k)]


def lock():
    assert len(PANELS)==24 and len(set(facts(j) for j in range(N)))==N==12
    forms=[message(p,j) for p in PANELS for j in range(N)]
    assert len(set(forms))==len(forms)==288 and not original.blocked().intersection(forms)
    for u,k,r in PANELS:
        for j in range(N):
            a,b=facts(j)
            t=message((u,k,r),j)
            v=message((u,k,1-r),j)
            assert Counter(t.split())==Counter(v.split()) or u=="and"
            assert Counter(clean(t))==Counter(clean(v)) and t!=v
            assert clean(t).index(a)<clean(t).index(b) if not r else clean(t).index(a)>clean(t).index(b)
    return signature([original.lock(),PANELS,SALT,SHIFT,HELD,LEVELS,LARGE,LIMIT,forms])


def grade(panel,j,out):
    u,k,r=panel
    job,item=facts(j)
    tokens=clean(out["text"])
    first100=tokens[:100]
    opening=first(out["text"])
    w=clean(opening)
    role=dict(job=job,item=item,request=message(panel,j))
    given=origin("sentence",role,dict(text=opening,reason="end"))
    conjunction=int(job in first100 and item in first100)
    target=job if k=="job" else item
    other=item if k=="job" else job
    end=out["reason"]=="end"
    grams=list(zip(first100,first100[1:],first100[2:],first100[3:]))
    return dict(success=conjunction if k=="story" else exact(out,target),
         first_job=int(job in w),first_item=int(item in w),line=int(job in w and item in w),
         job=int(job in first100),item=int(item in first100),name=int(bool(given)),
         wrong_role=exact(out,other) if k!="story" else 0,
         short=int(end and len(tokens)<20),four=len(grams),distinct=len(set(grams)),
         repeated=int(len(set(grams))<len(grams)),blocked=out["blocked"],stop=int(end),
         words=len(tokens),pieces=len(out["ids"]),reply=signature(out))


def compare(x,y,a,b):
    # x,y ordinary with the job and item first. a,b crossed, same two orders.
    left,right=x["success"],y["success"]
    v,w=a["success"],b["success"]
    return dict(first=left,second=right,spoiled=left*(1-right),repaired=right*(1-left),
            discordant=int(left!=right),both=left*right,neither=(1-left)*(1-right),
            changed=int(x["reply"]!=y["reply"]),flip=int(left!=right and v==right and w==left),
            untouched=int(left!=right and v==left and w==right),both_lost=left*right*(1-v*w),
            after_first=v,after_second=w,exchange_loss=left*(1-v)+right*(1-w),
            exchange_repair=(1-left)*v+(1-right)*w)


def summarize(examples,a):
    totals=[]
    turns=[]
    lanes=arms(a)
    for panel in PANELS:
        u,k,r=panel
        by=examples[title(panel)]
        other=examples[title((u,k,1-r))]
        for level in lanes:
            seq=by[level]
            fields=[key for key in seq[0]["marks"][0] if key!="reply"]
            flat=[row for trial in seq for row in trial["marks"]]
            assert len(flat)==N*2
            totals.append(dict(form=u,request=k,order=r,level=level,n=len(flat),
                **{z:sum(row[z] for row in flat) for z in fields}))
        for d in (0,1):
            ordinary=by["ordinary"][d]
            donor=other["ordinary"][d]
            assert all(by["full"][d][x]==donor[x] for x in
                       ("changed","initial","final","transcript","count","marks"))
            assert all(t[d]["request"]==ordinary["request"] and t[d]["donor"]==donor["request"]
                and t[d]["account"]==ordinary["account"] and t[d]["input"]==ordinary["input"]
                for t in by.values())
            assert ordinary["changed"]==ordinary["request"]
            assert all(by[z][d]["account"]==examples[title((u,l,r))]["ordinary"][d]["account"]
                       for l in REQUESTS for z in lanes)
            if not r:
                for z in lanes:
                    for j in range(N):
                        pair=compare(ordinary["marks"][j],donor["marks"][j],
                              by[z][d]["marks"][j],other[z][d]["marks"][j])
                        turns.append(dict(form=u,request=k,draw=d,j=j,level=z,**pair))
    paired=[]
    complete=[]
    for u in FORMS:
        for z in lanes:
            for k in REQUESTS:
                subset=[v for v in turns if (v["form"],v["level"],v["request"])==(u,z,k)]
                assert len(subset)==N*2
                paired.append(dict(form=u,request=k,level=z,n=len(subset),
                       **{f:sum(v[f] for v in subset) for f in subset[0] if f not in
                             ("form","request","draw","j","level")}))
        whole=sum(all(examples[title((u,k,r))]["ordinary"][d]["marks"][j]["success"]
                      for k in REQUESTS for r in (0,1)) for j in range(N) for d in (0,1))
        complete.append(dict(form=u,n=2*N,whole=whole))
    at={(r["form"],r["request"],r["level"]):r for r in paired}
    def good(r):
        return min(r["first"],r["second"])>=18 and r["first"]-r["second"]<=2 and r["spoiled"]<=4
    words=all(good(at[u,"story","ordinary"]) for u in HELD)
    brief=all(min(at[u,k,"ordinary"][s] for s in ("first","second"))>=20 for u in HELD for k in REQUESTS[1:])
    visit=all(v["whole"]>=14 for v in complete if v["form"] in HELD)
    qualified=int(words and brief and visit)
    signal={}
    if "rivet" in lanes:
        candidate=[at[u,"story","rivet"] for u in HELD]
        support=all(c["discordant"]>=4 for c in candidate) and sum(c["discordant"] for c in candidate)>=8
        over=sum(c["flip"]-at[u,"story","rolling"]["flip"] for u,c in zip(HELD,candidate,strict=True))
        moved=all(3*c["flip"]>=2*c["discordant"] and c["both_lost"]<=2 for c in candidate)
        signal=dict(eligible=int(support),lead=over,carried=int(support and moved and over>=4))
    return dict(totals=totals,paired=paired,complete=complete,comparisons=signature(turns),
      decision=dict(words=int(words),brief=int(brief),visit=int(visit),passed=qualified,**signal)),turns
