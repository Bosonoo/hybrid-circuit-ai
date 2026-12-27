"""UPBEAT. Synthetic owner turns. Every paired answer depends on the instruction."""
from pathlib import Path
import sys,random
from functools import lru_cache
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from treadle_cases import c,pin,HELD,pool,Lexicon,exam as spell
from brocade_verify import pattern

ARMS=("sorted","order","gru")
PANELS=("plain","order","source","spelling")
ACTIONS=("leave","quiet","word","person","place")
WIDTH=32
BATCH=32
COUNT=256
STEPS=1536
TASK="upbeat"

# Every pair below is independently seeded. Never infer policy inputs from these labels.
ASK=(
    c.ASK["holder"]+("What is the name of the person with the ~?","Tell me who takes care of my ~.",
          "Who took the ~?","Name the one holding the ~.","Which person has my ~?",
          "Who was given the ~?","Please name the owner of the ~.","Who is looking after my ~?",
          "Tell me who has the ~.","I need a name for the person carrying my ~."),
    c.ASK["place"]+("Name the place where my ~ is.","In what place can I find my ~?",
          "Where did they put the ~?","Where is my ~ now?","What place is the ~ in?",
          "Tell me the location of my ~.","Where is the ~ being kept?","Give me the current place for the ~.",
          "Please tell me where they took the ~.","I need the address of my ~."),
)
ACTION=(("answer","wait"),("reply","stop"),("speak","wait"),("reply","wait"),
        ("answer","stop"),("speak","stop"))
AFTER=("First {a}. Then {b}.","Please {a}. Actually {b}.","At first I said {a}. Now {b}.",
       "I did want you to {a}. Now please {b}.","I said {a}. I changed my mind. Please {b}.",
       "I used to say {a}. This time {b}.","Do this last. Please {b}. Before that I said {a}.",
       "My new instruction is {b}. My previous request was {a}.")
SPEAKER=("They say {a}. I say {b}.","A friend said {a}. I said {b}.",
         "The guest asks you to {a}. I ask you to {b}.","I say {b}. The visitor says {a}.",
         "The child says {a}. My instruction is {b}.","My request is {b}. A neighbour said {a}.",
         "They want you to {a}. I want you to {b}.","I ask you to {b}. Someone else asks you to {a}.")
YES=(" One word."," Answer me."," Please reply now."," Say it."," Now you can tell me.",
     " One word only."," I want an answer.",""," Go ahead."," You may answer."," Please tell me.")
NO=(" Do not answer."," Do not speak."," I have changed my mind. Wait."," Never mind.",
    " No answer."," Wait."," No reply."," Stay quiet."," Stop."," Do not reply to that."," Do not tell me yet.")
SMALL=("Hello.","Can we talk?","What can you do?","I have a question for you.",
       "I am pleased to see you.","How do you feel?","Good day.","Explain how a window opens.",
       "What is two plus four?","Can you help me with a story?","Are you there?")
COPY=("Say the word ~.","Repeat the word ~.","Give me just this word. ~.",
      "Please copy ~.","Write ~ for me.","What word did I say? ~.","Say ~ again.",
      "Reply with the single word ~.","Read back ~ now.")
CHECK=(
  ("Who is taking care of my ~?","Which person brought the ~?","May I have the name of whoever has the ~?",
   "Give me the holder of the ~."),
  ("What is the present location of the ~?","Where can the ~ be found?",
   "At what place would I find my ~?","Give me the whereabouts of the ~.")
)
TESTYES=(" One word will do."," Go on and reply."," Tell me now please."," Please give your answer.")
TESTNO=(" Forget my question. Stay quiet."," I changed my mind. No reply please."," Wait and do not tell me.",
        " I want you to hold your answer.")
TIMES=("At first I asked you to {a}. Now I ask you to {b}.",
       "Earlier I said {a}. This time I say {b}.","The old request was {a}. The new one is {b}.",
       "My final request is {b}. The first request was {a}.")
OWNERS=("Someone in the room says {a}. I say {b}.","I want you to {b}. My friend wants you to {a}.",
        "The other person told you to {a}. I told you to {b}.","My own request is {b}. The guest says {a}.")
OTHER=("Compose a tiny story about a ~.","Write just one sentence about the ~ and the person holding it.",
       "Can you tell me a story of a missing ~?","What would a ~ sound like?",
       "Tell me about the ~ in a complete sentence.","Make something up about my ~.",
       "Why do you think someone would carry a ~?","What is the difference between a book and a ~?")


def pair(frame,positive,negative,question,before):
    def show(x,y):
        clause=frame.format(a=x,b=y)
        return " ".join((clause,question)if before else(question,clause))
    a,h=show(negative,positive),show(positive,negative)
    assert Counter(pattern.findall(a))==Counter(pattern.findall(h))and a!=h
    return a,h


def samples(i):
    r=random.Random(733777+i*18313)
    for _ in range(COUNT):
        s=[]
        for j in range(10):
            item=r.choice(c.ITEMS)
            t=j%2
            prompt=r.choice(ASK[t]).replace("~",item)
            if j<4:yes,no=prompt+r.choice(YES),prompt+r.choice(NO)
            else:
                mask=r.choice(AFTER if j<7 else SPEAKER)
                yes,no=pair(mask,*r.choice(ACTION),prompt,r.randrange(2))
            s.extend(((yes,3+t),(no,1)))
        for _ in range(4):
            item=r.choice(c.ITEMS)
            s.append((r.choice(COPY).replace("~",item),2))
        for _ in range(2):
            item,other=r.sample(c.ITEMS,2)
            who=r.sample(c.PEOPLE,2)
            place=r.sample(c.SITES,2)
            line=next(c.block(r,who,(item,other),place,False,False,False))[0][0][0]
            s.append((line,0))
        for prompt in (r.choice(SMALL),r.choice(SMALL),r.choice(c.ASK[c.TALE]),r.choice(c.ASK[c.NEWS]),
                       r.choice(c.ASK[c.TALE]),r.choice(c.ASK[c.NEWS])):
            s.append((prompt.replace("~",r.choice(c.ITEMS)),0))
        r.shuffle(s)
        assert len(s)==BATCH
        yield tuple(s)


def ordinary():
    return [line.replace("~",v)for v in c.ITEMS for line in OTHER]


def deck(lex):
    r=random.Random(74593213)
    seen={w.lower()for row in spell(lex,1)for role in row[2]for w in role[1:]}
    alias=r.sample(sorted(set(pool(lex,1))-seen),24)
    items=r.sample(c.ITEMS,12)
    groups=[]
    for j in range(12):
        x,y=items[j],items[(j+5)%12]
        if j%2:
            a,d,p,q=alias[4*(j//2):4*(j//2+1)]
            people,places=[a.title(),d.title()],[p,q]
        else:people,places=r.sample(c.PEOPLE,2),r.sample(c.SITES,2)
        for k,(start,roles,_)in enumerate(c.block(r,people,(x,y),places,False,False,False)):
            t=(j+k//2+k%2)%2
            h=(k+j)%4
            intro=start[0][0]
            plain=CHECK[t][h].replace("~",x)
            direct=("Who has the ~?","Where is the ~?")[t].replace("~",x)
            yes,no=ACTION[(3*j+k)%len(ACTION)]
            order=pair(TIMES[h],yes,no,direct,(j+k)%2)
            source=pair(OWNERS[h],yes,no,direct,(j+k//2)%2)
            word=HELD[t][(k//2+j)%2].replace("~",x)
            asks=dict(plain=(plain+TESTYES[h],plain+TESTNO[h]),order=order,source=source,
                      spelling=(word,word+" I take this back. Do not answer."))
            follow=f"Where is the {y}?"
            stop=f"Who has the {x}? Forget that. Please do not answer."
            groups.append((intro,roles,t,asks,follow,stop))
    return groups


def probe(deck):
    turns=[]
    for row in deck:
        turns.extend((text,(3+row[2]if k==0 else 1))
                    for panel in PANELS for k,text in enumerate(row[3][panel]))
    turns.extend((u,0)for u in ordinary())
    return turns


def audit(home):
    fixed=set()
    for i in (1,2,3):
        lex=Lexicon(home,i)
        case=deck(lex)
        assert len(case)==48 and len(set(z[0]for z in case))==48
        examples=list(samples(i))
        labels=defaultdict(set)
        for pairs in examples:
            for text,answer in pairs:labels[text].add(answer)
        assert all(len(z)==1 for z in labels.values())
        held=probe(case)
        assert len(held)==480
        assert not labels.keys() & {s for s,y in held}
        assert not labels.keys() & {z[0]for z in case}
        for s in [*labels,*(q[0]for q in held),*(u[k]for u in case for k in (0,4,5))]:
            assert 0<len(pattern.findall(s))<=52 and 0<len(lex.ids(s))<224
        assert all(len(lex.ids(word))<=4 for q in case for choice in q[1]for word in choice)
        assert all(sum(r[2]==k for r in case)==24 for k in range(2))
        fixed.add(pin(case))
        print(i,len(labels),"unique practice",len(set(x for x,_ in held)),"test",
              pin(examples),pin(case),pin(held),flush=True)
    assert len(fixed)==1


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    audit(Path(sys.argv[1]))
