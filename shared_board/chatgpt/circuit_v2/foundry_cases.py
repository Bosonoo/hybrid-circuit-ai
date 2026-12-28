"""FOUNDRY. Same lesson inventory and exposure, fixed vs varying tool consequences."""
import sys,itertools,random,hashlib
from pathlib import Path
from collections import Counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stagecall_cases as old
from stagecall_cases import c,pin,pattern,Lexicon,N,SLOTS,STEPS,LATER
from foundry_world import OBJECTS,EVENTS

ARMS=("steady","vary")
FRESH=tuple((j,j+4)for j in range(4))
SEEN=tuple(k for k in itertools.combinations(range(8),2)if k not in FRESH)
TRIALS=("ask","act","name","switch","quiet","reword","implicit","split","aside")
LESSONS=("ask","act","ask","act","switch","word","name","quiet")
LINES=("Two game switches.","Model town switches.","Test two switches.")
TOUCH=("I pressed the ~. Then @.","I tried the ~ and @.","I touched the ~ and @.")
REQUEST=("We need to @.","Please help us @.","The goal is to @.")
WIN=("I said to #. Now @.","Forget my plan to #. Please @.","Please @. Forget the plan to #.")
POINT=("Which object? Its name alone.","Give just the object to press.","Name only the right switch.")
WRITE=("Write a story. Show the owner using the switch there.",
       "Tell a story with the person, place and switch.",
       "Write how the owner can help there in a story.")
OPEN=("At the +, * had the ~.","* was at the + with the ~.","* had taken the ~ to the +.")
ACTION=("* pressed the ~.","* reached out and pressed the ~.","* touched the ~.")
NEG=(" Wait. Do not reply."," Cancel this. Keep quiet."," Stop. Say nothing.")
HELD=("The people here are using two switches.",
      "I found that using the ~ did this. @.","Our task is to @. Write about the person solving it there.")


def choose(r,held=False):
    # Reserve one third of the combinations of lead and demonstration wording.
    # Every individual lead and demonstration remains available in practice.
    def pick(group):return r.choice(group)
    k=r.randrange(3)
    variant=k if held else (k+r.choice((1,2)))%3
    return (LINES[k],TOUCH[variant],pick(REQUEST),pick(WIN),pick(POINT),pick(WRITE),
        pick(OPEN),pick(ACTION),pick(NEG),pick(LATER),r.randrange(2),r.randrange(2))


def form(tools,mapping,order,knobs,reword=False):
    head,button=HELD[:2]if reword else knobs[:2]
    def part(n):
        effect=EVENTS[tools[n^mapping]].result
        return button.replace("~",OBJECTS[tools[n]]).replace("@",effect.capitalize()if reword else effect)
    return " ".join((head,part(order),part(1-order)))


def line(tools,mapping,order,goal,knobs,style):
    _,_,ask,swap,word,story,opening,act,cancel,_,phrase,index=knobs
    obj=OBJECTS[tools[goal^mapping]]
    event=EVENTS[tools[goal]]
    need=event.request[phrase]
    distractor=EVENTS[tools[1-goal]].request[phrase]
    change=style in ("switch","word")
    pre=form(tools,mapping,order,knobs,style=="reword")
    if style=="implicit":need=event.outsider
    question=(swap if change else ask).replace("@",need).replace("#",distractor)
    if style=="aside":question="Imagine we had to "+distractor+". Now "+need+"."
    if style=="reword":question=HELD[2].replace("@",event.indirect)
    elif style in ("ask","word"):question+=" "+word
    elif style=="name":question+=" "+story+" Use the "+obj+"."
    else:question+=" "+story
    if style=="quiet":question+=cancel
    if style=="quiet":response=""
    elif style in ("ask","word"):response="~"
    else:
        response=" ".join((opening,event.problem[index],act,event.result.capitalize()+".",event.finish[index]))
    return pre,question,response


def account(r,pair,held):
    def two(names):return r.sample(names[-8:]if held else names[:-8],2)
    return r.choice(list(c.block(r,two(c.PEOPLE),[OBJECTS[v]for v in pair],two(c.SITES),False,False,False)))[:2]


def course(i,j,variant):
    assert variant in ARMS and 1<=j<=STEPS and i in (1,2,3)
    r=random.Random(2819177+i*109229+j*751)
    pair=r.choice(SEEN)
    task=LESSONS[(j-1)%len(LESSONS)]
    # Equal presentations. Both accounts see both goals. Only one changes the wiring.
    who=r.randrange(2)
    first=r.randrange(2)
    for group in range(2):
        start,roles=account(r,pair,False)
        mapping=int(variant=="vary"and group==who)
        order=first^group
        knobs=choose(r)
        for goal in r.sample([0,1],2):
            pre,query,response=line(pair,mapping,order,goal,knobs,task)
            chosen=roles[goal^mapping]
            other=roles[1^(goal^mapping)]
            kind=c.CANCEL if task=="quiet"else c.TALE if task not in ("ask","word")else "tool"
            query=pre+" "+query
            turn=(query,response,kind,()if task=="quiet"else chosen,())
            finish=(knobs[9].replace("@",other[0]),"+","place",other,())
            yield (*start,turn,finish)


def batch(i,j,arm):
    return [*course(i,j,arm),*old.batch(i,j)[4:]]


def training(i,j,lex,arm):
    # Match padding too. BPE lengths can differ when a rare holder moves into a story.
    samples=[]
    for name in ARMS:
        b=batch(i,j,name)
        samples.append((b,[lex.package(t)for t in b]))
    size=(max(len(z[0])for _,rows in samples for z in rows)+31)//32*32
    assert size<=384
    return (*samples[ARMS.index(arm)],size)


@lru_cache(None)
def deck():
    # Each group has two assignments x two goals. Change the mapping without changing
    # either the cast or the words. Reserve whole unordered edges and query families.
    samples=[]
    r=random.Random(2833407)
    related=r.sample(SEEN,12)
    for j,pair in enumerate((*related,*FRESH,*FRESH,*FRESH)):
        start,roles=account(r,pair,True)
        opening=start[0][0]
        knobs=choose(r,True)
        order=j%2 if j<12 else ((j//4)^j)%2
        for flip,goal in itertools.product(range(2),repeat=2):
            good=goal^flip
            follow="Where is the "+roles[1-good][0]+" now? Answer with just the place."
            branch={}
            for style in TRIALS:
                pre,text,_=line(pair,flip,order,goal,knobs,style)
                branch[style]=(pre+" "+text,)if style!="split"else (pre+" Say nothing yet.",text)
            samples.append((j,pair,flip,goal,order,opening,(roles[good],roles[1-good]),follow,branch))
    return tuple(samples)


def validate():
    assert len(deck())==96 and len({v[5]for v in deck()})==24
    for m in range(0,96,4):
        a,b,d,e=deck()[m:m+4]
        assert len(set(u[5]for u in (a,b,d,e)))==1
        assert a[6]==e[6]==b[6][::-1]==d[6][::-1]
        for p in TRIALS:
            for first,last in ((a,d),(b,e)):
                t,u=(v[-1][p]for v in (first,last))
                if p!="name":assert Counter(pattern.findall(" ".join(t)))==Counter(pattern.findall(" ".join(u)))
                assert t!=u and len(t)==len(u)
    for z in deck():
        for line0 in (z[5],z[7],*(t for v in z[8].values()for t in v)):
            assert len(pattern.findall(line0))<=52,line0
        assert z[8]["split"][1]in z[8]["act"][0]
    return pin(deck())
