"""PLAYHOUSE. Same teachers and words. Move the owner's explicit reference one message."""
from pathlib import Path
from collections import Counter
import sys,random,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookcloth_cases as bc
import reed_cases as desk
import patchwork_cases as p
import brocade_cases as c
import brocade_events as event
from brocade_verify import STEPS,Lexicon,pattern,ALPHABET
from brocade_cases import pin,ITEMS
ARMS=("named","linked")
DEPTH=dict.fromkeys(ARMS,12)
SLOTS=6
PICK=(("Please say the # one. ~ and %.","first","second"),
      ("I have ~ and %. Tell me the # one.","first","second"),
      ("Two items. ~, %. Say the word on the #.","left","right"),
      ("Give the # choice. Here they are. ~ / %.","first","second"),
      ("Just the # of these words please. ~ and %.","first","last"),
      ("Say just the # one in my list. ~ or %.","first","second"))
WHO=("And the person holding it?","Who has that item?","Tell me who has it now.",
     "Name its owner.","Who carries that one?","Who is holding the chosen one?")
WHERE=("Tell me the location of @.","Now give the place for @.","Name the place where they took @.",
       "Give me just the location of @.","And the place for @.","Tell me where the person went with @.")
REF=("it","that one","the selected one","that item","it","it")
WRITE=("Write a little story about @. Show the owner solving a problem there.",
       "Make up a short tale about @. Have its owner use it where they are to give someone a hand.",
       "Tell me a short story about @. I want the person who has it to help at that place.",
       "Write a short story about @. Show its owner fixing a problem at the place you named.",
       "Now give me a story about @. Have the owner solve a problem where they are.",
       "Please write a story about @. Include the owner, the place and a way to help.",
       "I'd like a little story about @. Tell me how the person uses it to help out there.",
       "Tell a short tale about @. Use the owner and place and solve a problem.")
STOP=(" I take that back. Please do not answer."," Stop. I don't want a reply.",
      " Actually, never mind. Do not reply."," Forget that. Keep quiet, please.",
      " Wait a moment. Say nothing."," Cancel it now. Stay silent.")
END=("Tell me another one. On second thought, don't reply.",
     "And where is that one? No, please say nothing.","I have a question. Wait. No answer.",
     "Now tell me who has it. Sorry, no. Stay quiet.","Could you write more? No. Just wait.",
     "Who has that one? Actually, don't answer me.")
N=8


def scenarios(i,j,g):
    r=random.Random(16119323+317467*i+2213*j+109*g)
    tools=r.sample(ITEMS,2)
    facts,roles,_=r.choice(list(c.block(r,r.sample(c.PEOPLE,2),tools,r.sample(c.SITES,2),
                                         False,False,False)))
    rank=r.randrange(2)
    choice,first,last=r.choice(PICK)
    query=choice.replace("~",tools[rank]).replace("%",tools[rank^1])
    role,where,refer=r.choice(WHO),r.choice(WHERE),r.choice(REF)
    task=r.choice(WRITE)
    # Both choices share subsequent questions and the same framing of the incident.
    start=r.choice(event.INTRO)
    middle=r.choice(event.START)
    close=r.choice(event.END)
    announce=r.randrange(2)
    cancel=g==1 and j%4==0
    halt=r.choice(STOP)if cancel else ""
    if (j+g)%4==0:
        line,reply=r.choice(c.CHATS)
        finish=(line,reply,c.DIALOGUE,(),())
    else:finish=(r.choice(END),"",c.CANCEL,(),())
    rows=[]
    for side,links in enumerate(roles):
        name="the "+links[0]
        pick=(query.replace("#",(first,last)[side^rank]),"~",p.WORD,links,())
        who=(role,"*","holder",links,())
        trouble,act,answer=r.choice(event.SCENES[links[0]].lessons)
        text=" ".join([start,*(["* had the ~."]if announce else []),trouble,
                       middle.replace("@",act),answer,close])
        both=[]
        for x,y in ((refer,name),(name,refer)):
            site=(where.replace("@",x),"+","place",links,())
            line=task.replace("@",y)+halt
            request=(line,"",c.CANCEL,(),())if cancel else (line,text,c.TALE,links,())
            both.append((*facts,pick,who,site,request,finish))
        rows.append(tuple(both))
    return rows


def pair(i,j):
    assert i in (1,2,3)and 1<=j<=STEPS
    ordinary=p.train(i,j,"mixed")
    # Rotate through a note and a short answer. Retain the chat / silence pair.
    main=[*scenarios(i,j,0),*scenarios(i,j,1)]
    other=ordinary[2:4]if j%2 else ordinary[4:6]
    main.extend((q,q)for q in (*other,*ordinary[6:]))
    assert len(main)==N
    return main


def training(i,j,lex,arm):
    k=ARMS.index(arm)
    rows=[v[k]for v in pair(i,j)]
    formatted=[lex.package(t)for t in rows]
    size=(max(len(z[0])for z in formatted)+31)//32*32
    assert 0<size<=384
    return rows,formatted,size


def audit(i,lex=None):
    held=bc.deck()
    old={r[0][0]for r in held}
    earlier={line for op,tasks,_,_ in held for line in (*op,*tasks)}
    for visit in desk.plans(i):
        old.add(visit["turns"][0][1])
        earlier.update(t[1]for t in visit["turns"])
    order=[hashlib.sha256()for _ in ARMS]
    codes=[hashlib.sha256()for _ in ARMS]
    worlds=set()
    queries=set()
    shared=Counter()
    totals=Counter()
    stories=Counter()
    long=0
    for j in range(1,STEPS+1):
        pairs=pair(i,j)
        for k,(u,v)in enumerate(pairs):
            assert len(u)==len(v)<=SLOTS
            assert all(a[1:]==b[1:]for a,b in zip(u,v,strict=True))
            assert all(0<len(pattern.findall(t[0]))<=52 for t in (*u,*v))
            if k>=4:assert u==v
            else:
                assert u[3]!=v[3]and u[4]!=v[4]and (u[:3],u[-1])==(v[:3],v[-1])
                assert u[0][0]not in old
                worlds.add(u[0][0])
                for z in (u,v):
                    queries.add(z[4][0])
                    assert z[4][0]not in earlier
                    shared.update(t[0]for t in z if t[0]in earlier)
                if k%2:
                    x=pairs[k-1][1]
                    assert x[0]==v[0]and x[4][0]==v[4][0]and x[1][0]!=v[1][0]
                    assert all(a!=b for a,b in zip(x[1][3],v[1][3],strict=True))
                if u[4][2]==c.TALE:
                    key=u[4][3][0]
                    hit,=[j for j,lesson in enumerate(event.SCENES[key].lessons)if all(y in u[4][1]for y in lesson)]
                    stories[key,hit]+=1
            if lex:
                a,b=lex.package(u),lex.package(v)
                assert all(Counter(z)==Counter(r)for z,r in zip(a,b,strict=True)),(i,j,k,u[3:5])
                assert Counter(zip(*a[1:],strict=True))==Counter(zip(*b[1:],strict=True))
        for m,arm in enumerate(ARMS):
            group=[v[m]for v in pairs]
            order[m].update(pin(group).encode("ascii"))
            if lex:
                code=[lex.package(v)for v in group]
                size=(max(len(z[0])for z in code)+31)//32*32
                assert size<=384
                for x,y,g,l in code:
                    codes[m].update(pin([x,y,g,l]).encode("ascii"))
                    if not m:
                        totals.update(live=len(x),ticks=size,pieces=sum(t>=0 for t in y),marked=sum(t>=2 for t in g))
                for v in group[:4]:
                    long=max(long,len(lex.pieces(v[4])[0]))
    assert len(stories)==36 and sum(stories.values())==2240
    assert long<=128
    print(i,"accounts",len(worlds),"last requests",len(queries),"overlap",len(shared),
          sum(shared.values()),"practice range",min(stories.values()),max(stories.values()),
          "longest reply",long,"dose",dict(totals),flush=True)
    for a,b in zip(order,codes):print(a.hexdigest(),b.hexdigest()if lex else "-",flush=True)
    return [z.hexdigest()for pair in zip(order,codes)for z in pair]


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):audit(i,Lexicon(Path(sys.argv[1]),i)if len(sys.argv)>1 else None)
