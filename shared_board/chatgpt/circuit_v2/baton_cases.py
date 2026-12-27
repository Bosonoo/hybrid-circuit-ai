"""BATON. Composition of approvals, rejected topics, quotations and silence.
The question is the sole input. Word spans are available for loss or grading only.
"""
import sys,random,re
from pathlib import Path
from collections import Counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import promptbook_cases as old
from promptbook_cases import pin,BRANCH,CUES

STEPS=512
BATCH=32
KINDS=("rc","gru")
COURSES=("parallel","cross")
ARMS=tuple(k+"_"+c for k in KINDS for c in COURSES)
HEAD=("For a short story, ","For the next chapter, ","For my account, ","For the ending, ",
      "In this visit, ","For the new story, ","On the next page, ","This time, ","For the example, ")
FRAME=(
 ("choose % over #.","write about % and skip #.","focus on % instead of #.","include % but leave out #.",
  "use %. Do not choose #.","tell me about %. Leave # out.","make % the subject. I have rejected #.",
  "pick %. My earlier choice of # is out.","go ahead with %. Ignore my note about #.",
  "use % rather than #.","write about % please. Forget #.","keep %. Someone else wanted #."),
 ("leave out # and choose %.","skip # and write about %.","instead of #, focus on %.","ignore # but include %.",
  "do not choose #. Use %.","leave # out. Tell me about %.","I have rejected #. Make % the subject.",
  "my earlier choice of # is out. Pick %.","ignore my note about #. Go ahead with %.",
  "forget #. Use % instead.","I considered #. Write about % please.","someone else wanted #. Keep %."))
SOLO=("describe %.","focus on %.","tell me about %.","include %.","use %.","write about %.",
      "have them solve the problem of %.","I would like you to include %.","make % our subject.")
WITHDRAW=(" Cancel that. Do not answer."," Ignore this. No reply."," Actually, wait. Say nothing.",
          " I withdraw that request. Please stay quiet."," Never mind. Do not write anything.",
          " That was a quote. It is not my instruction."," Wait. Don't answer now."," Hold off. I changed my mind.")
QUIET=("What time is it?","How are you?","Give me a short story.","Please say hello to me.",
       "Where did you put it?","Do you know who has the map?","Remember the last two names.",
       "I might ask for a story later.","Stop writing.","We can talk later.")
TRAIN_TOPICS=("a runaway wagon","the empty train","the flooded floor","a loose thread","the missing tickets",
              "a stopped elevator","rain on the grass","the closed gate","a borrowed pan","three missing cups",
              "a bowl on a table","the broken horn","an icy path","an apple","a spare coin","an old suitcase",
              "a pair of scissors","my burnt toast","mending a net","turning a page","telling time",
              "passing a message","a door that will not open","rescuing a kitten","an unfinished drawing")
FIRST=("tell the story of % but not #.","keep % and discard #.","I pick %. The idea about # is withdrawn.",
       "let it be about %. I had considered #.","I still want %. The line 'choose #' was a quote.",
       "go with % and not with #.")
LAST=("not #, tell the story of %.","discard # and keep %.","the idea about # is withdrawn. I pick %.",
      "I had considered #. Let it be about %.","the line 'choose #' was a quote. I still want %.",
      "do not go with #. Go with %.")
PREFACE=("In a short article, ","For a new tale, ","In the report, ","On a blank page, ")
CANCEL=(" Skip my whole request. No answer."," Wait, I cancel the story. Please do not reply.",
        " That is a quotation only. Do not respond."," I've changed my mind. Hold off on writing.")
EXTRA=("loose bolts","the wrongly labelled boxes","a leaking pipe","an overgrown garden","a stray duckling",
       "paper torn down the middle","a scooter with a flat tyre","a puzzle with a gap","the spilled coffee",
       "a stamp that will not stick","the uneven track","a forgotten lunch","the shattered window",
       "a long queue outside the bakery","how to get across a stream","a torn envelope",
       "a pile of dirty dishes","an empty picture frame","a bicycle with no chain","the unhappy neighbour",
       "a slow train at the platform","a scratching noise","a stone in a shoe","the last ripe pear")
HELD=("old_cue","old_fresh","old_change","old_cancel","four","single","cancel","quoted","chat")
word=re.compile("[A-Za-z]+")


def code(n,new):
    assert 0<=n<216
    return ("vu"if new else "zi")+"rnlhmb"[n//36]+"aoeuyi"[n//6%6]+"gtfwrk"[n%6]+"a"


def mark(head,form,x,y="",tail="",silent=False):
    assert form.count("%")==1 and ("#"in form)==bool(y)
    text=head+form
    goal=x if not silent else ""
    positions=[]
    for sym,part in (("%",x),("#",y)):
        if not part:positions.append(());continue
        left=text.split(sym)[0].replace("%",x).replace("#",y)
        n=len(word.findall(left))
        positions.append(tuple(range(1+n,1+n+len(word.findall(part)))))
    line=text.replace("%",x).replace("#",y)+tail
    source=word.findall(line)
    assert 1<=len(source)<=52
    for part,sites in zip((x,y),positions,strict=True):
        assert [source[n-1]for n in sites]==word.findall(part)
    return line,positions[0]if goal else (0,),positions[1]


def topics(r):
    if r.randrange(3)==0:return r.sample(TRAIN_TOPICS,2)
    x,y=r.sample(range(216),2)
    return ((code(x,False),code(y,False))if r.randrange(2)else
            ("the "+code(x,False)+" task","the "+code(y,False)+" task"))


def block(i,j):
    r=random.Random(9234501+i*104729+j*37)
    course=[[],[]]
    for half in (0,1):
        f,g=(r.sample(group,2)for group in FRAME)
        head=r.choice(HEAD)
        for h in (0,1):
            x,y=topics(r)
            here,other=(f,g)if h==0 else (g,f)
            for a in (0,1):
                for pattern in (here[0],other[1]if a else here[1]):
                    course[a].extend(mark(head,pattern,u,v)for u,v in ((x,y),(y,x)))
    common=[]
    for k in range(4):
        head=r.choice(HEAD)
        x,y=topics(r)
        single=r.choice(SOLO)
        two=r.choice(FRAME[k%2])
        common.extend((mark(head,single,x),mark(head,two,x,y,r.choice(WITHDRAW),True),
                       mark(head,single,y,"",r.choice(WITHDRAW),True),(r.choice(QUIET),(0,),())))
    order=r.sample(range(BATCH),BATCH)
    return [[(b+common)[k]for k in order]for b in course]


@lru_cache(None)
def deck():
    data=[]
    def add(panel,j,n,m):
        msg,sites,wrong=m
        data.append(dict(panel=panel,j=j,part=n,line=msg,sites=sites,rival=wrong))
    for j,(_,roles,tasks,_)in enumerate(old.deck()):
        tool=roles[0][0]
        for name,(line,a)in zip(BRANCH,tasks,strict=True):
            if a<0:
                add("old_cancel",j,0,(line,(0,),()))
                continue
            if name.startswith("change"):
                part=int(name[-1])
                other=tasks[6+(1-part)][1]
                y=CUES[tool][other][0]
                form=line.replace(CUES[tool][a][0],"%").replace(y,"#")
                add("old_change",j,part,mark("",form,CUES[tool][a][0],y))
            else:
                fresh=name.startswith("fresh")
                x=CUES[tool][a][int(fresh)]
                add("old_fresh"if fresh else "old_cue",j,a,mark("",line.replace(x,"%"),x))
            assert data[-1]["line"]==line
    r=random.Random(2239612)
    pairs=r.sample([(x,y)for ix,x in enumerate(EXTRA)for y in EXTRA[ix+1:]],24)
    codes=r.sample(range(216),48)
    for j in range(48):
        h=PREFACE[(j//12+j%2)%4]
        x,y=pairs[j//2]if j%2==0 else [code(n,True)for n in codes[j-1:j+1]]
        if r.randrange(2):x,y=y,x
        form=(j//2)%6
        for t,f in enumerate((FIRST[form],LAST[form])):
            for b,(u,v)in enumerate(((x,y),(y,x))):
                add("four",j,2*t+b,mark(h,f,u,v))
        add("single",j,0,mark(h,("use the topic of %.","I would like a piece about %.","centre the story on %.")[j%3],x))
        add("cancel",j,0,mark(h,(FIRST,LAST)[(j+j//12)%2][form],x,y,CANCEL[j//2%4],True))
        add("quoted",j,0,mark(h,"we once said 'choose % over #'. That is only an example.",x,y,"",True))
        add("chat",j,0,mark("","Do you remember what we called %?",x,"","",True))
    return data


def audit():
    held=deck()
    assert len(held)==600 and set(q["panel"]for q in held)==set(HELD)
    messages={q["line"]for q in held}
    assert not set(EXTRA)&set(TRAIN_TOPICS)
    assert set(TRAIN_TOPICS).isdisjoint(x for items in CUES.values()for row in items for x in row)
    assert not {u for z in FRAME for u in z}&set(FIRST+LAST)
    print("BATON",pin(held),len(held),len(messages))
    for i in (1,2,3):
        courses=list(zip(*(block(i,j)for j in range(1,STEPS+1)),strict=True))
        count=0
        budgets=[]
        for u,v in zip(*courses,strict=True):
            assert len(u)==len(v)==BATCH
            def stats(rows):return Counter(w for m,*_ in rows for w in word.findall(m))
            assert stats(u)==stats(v)
            def good(batch):
                return Counter(tuple(word.findall(m)[j-1]for j in s)for m,s,_ in batch if s!=(0,))
            assert good(u)==good(v)
            count+=sum(stats(u).values())
            for batch in (u,v):assert all(m not in messages for m,*_ in batch)
        for course in courses:
            budgets.append(sum(BATCH*max(len(word.findall(m))for m,*_ in b)for b in course))
        print(i,pin(courses[0]),pin(courses[1]),count,*budgets)


if __name__=="__main__":audit()
