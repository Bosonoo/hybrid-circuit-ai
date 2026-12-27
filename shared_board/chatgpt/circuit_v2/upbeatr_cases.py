"""UPBEATR. Same admission, varied practice and an extra independent probe."""
from pathlib import Path
import sys,random
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import upbeat_cases as base
from upbeat_cases import (ASK,ACTION,AFTER,SPEAKER,YES,NO,SMALL,COPY,ARMS,PANELS,WIDTH,
                          BATCH,COUNT,STEPS,c,pattern,deck,pin,pair,probe,Lexicon)

EXTRA=(
    ("Will you say the name of the one who has the ~?","Can I get a name for the person who picked up the ~?",
     "Who has charge of this ~?","Who keeps the ~?","Whose ~ is this?",
     "Is there a name for the person with my ~?","Which of them is taking my ~?","Who picked up the ~?",
     "In whose care is the ~?","Tell me who is minding that ~.","Which one carries my ~?",
     "Give me a name for the one with the ~.","Can you name the person who brought my ~?",
     "I only need their name. Who has the ~?","Who has been watching my ~?",
     "Which person is responsible for the ~?","Name the person carrying my ~ please."),
    ("Give me the name of the place that has my ~.","What is the location of my ~?",
     "Where have they left my ~?","What place is holding the ~?","What is the place called for my ~?",
     "Where would I look for the ~?","Where should I go to get my ~?","Which site is holding this ~?",
     "Say the place they have the ~.","Will you tell me where my ~ went?","Where are they keeping my ~?",
     "What location did the ~ end up in?","Where do you go for the ~?","Tell me the site of my ~.",
     "Name that location for my ~.","In which place did they leave the ~?","Which location has my ~?"))
ADMIT=(" I am asking you."," Reply now."," Please do answer."," Answer in one word.",
       " One word is enough."," You can answer now."," You are free to tell me.",
       " I would like you to reply."," Please say it now."," Please answer this question.",
       " Tell me."," I need your answer."," Let me know.","","")
CANCEL=(" I take it back."," I changed my mind. Do not say it."," No answer please.",
        " Never mind that question."," Forget it."," Leave that alone."," Hold off on replying.",
        " Withdrawn. Please be quiet."," I would like you to wait."," I do not want your reply.",
        " Wait until later."," On second thought do not speak."," Skip it please.",
        " Stop and be quiet."," Do not answer this question."," Say nothing."," Hold on.")
TIME=("I said {a}. This is the current order. {b}.","Earlier I wanted you to {a}. Now please {b}.",
      "The previous instruction said {a}. The next one says {b}.","I say {b}. What I used to say was {a}.",
      "I once told you to {a}. This time please {b}.","Please {b}. That replaces the instruction to {a}.",
      "I originally asked you to {a}. Instead I say {b}.","Please {b} instead of the old request to {a}.",
      "I did say {a}. I mean {b}.","My latest order is {b}. I no longer mean {a}.",
      "Once I said {a}. Now I tell you to {b}.","Forget my request to {a}. Please {b}.")
VOICE=("My sister says {a}. What I say is {b}.","You hear me say {b} and them say {a}.",
       "One person asks you to {a}. My order is to {b}.","A stranger suggested you {a}. My request is {b}.",
       "My instruction is {b}. Your friend asks you to {a}.","Somebody wants you to {a}. I say {b}.",
       "The boy said {a}. I asked you to {b}.","I want you to {b}. They ask you to {a}.",
       "He says {a}. I say {b}.","She asks you to {a}. I would like you to {b}.",
       "I tell you to {b}. The reader tells you to {a}.","I asked you to {b}. They said {a}.")
NEUTRAL=(
    "What is a ~ used for?","What is a ~?","What is different about a ~ and a chair?",
    "Can you say something about a ~?","Explain what a ~ does.","What do you know about my ~?",
    "Tell me why I might need a ~.","Who could use a ~ in a story?","Which would you use to play music, a ~ or a shoe?",
    "How might a friend use my ~?","Would a ~ be any help?","What does a ~ look like?",
    "Why would I take a ~ home?","When would you want my ~?","Is a ~ loud?","How did they make the ~?",
    "Where would you buy a ~?","Would you say that a ~ is heavy?","What could be better than a ~?",
    "What would you do with a ~ on the beach?","Write a short note on the use of a ~.",
    "Give me a line about a ~.","Make a sentence with the word ~.","Write two lines to explain the ~.",
    "Can you describe my ~ in one line?","Describe a ~.","Write me an example involving the ~.",
    "Write a reply telling me about the ~.","Say something in a full sentence about a ~.",
    "Can you invent a tale about my ~?","Write a tale where they find my ~.",
    "I would love a little story with a ~ in it.","What is a good story about a ~?",
    "Give me a funny story involving the ~.","Please make up a new story with a ~.",
    "Think up a tale for a child about my ~.","Will you tell a short tale about someone with a ~?",
    "A quick story about a ~ please.","Make up an adventure for the person with a ~.",
    "Tell me what could happen to a ~.","Write about what a ~ might say.",
    "Can you give a description of my ~?","What if someone lost a ~?","Please explain the word ~ to me.")
LEADS=("","Please help. ","I have a question. ","One more thing. ","Before we go on. ","Just checking. ","Now. ")


def samples(i):
    r=random.Random(733777+i*18313)
    for epoch in range(COUNT):
        s=[]
        for j in range(10):
            item=r.choice(c.ITEMS)
            t=j%2
            lead=r.choice(LEADS)if r.random()<.15 else ""
            prompt=lead+r.choice(ASK[t]+EXTRA[t]).replace("~",item)
            if j<4:
                yes,no=prompt+r.choice(YES+ADMIT),prompt+r.choice(NO+CANCEL)
            else:
                mask=r.choice(AFTER+TIME if j<7 else SPEAKER+VOICE)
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
        for prompt in (r.choice(SMALL),r.choice(NEUTRAL),r.choice(NEUTRAL),r.choice(NEUTRAL),
                       r.choice(c.ASK[c.TALE]),r.choice(c.ASK[c.NEWS])):
            s.append((prompt.replace("~",r.choice(c.ITEMS)),0))
        r.shuffle(s)
        assert Counter(y for _,y in s)=={0:8,1:10,2:4,3:5,4:5}
        yield tuple(s)


# Fresh examiner questions. Fully cross item, answer type, question and pair order.
ASK2=(("Say who was trusted with the ~.","Who got the ~ in the end?","Who has possession of my ~?",
       "What was the name of the person entrusted with my ~?"),
      ("What place are they keeping the ~ at?","Where will I be able to get the ~?",
       "Name the destination of my ~.","What was the final location for my ~?"))
ACT=(("Answer if you can.","I no longer need an answer."),
     ("I want a word from you.","I want nothing from you."),
     ("You can give the answer now.","Stop and say nothing about it."),
     ("Please reply to my question.","No need to speak."))
TIME2=("I told you to {a}. I am now telling you to {b}.","My instruction now is {b}. The one before was {a}.",
       "At the start I said {a}. I have decided on {b}.","What I mean is {b}. What I meant before was {a}.")
VOICE2=("Our friend says {a}. What I want is {b}.","My own order is {b}. My brother says {a}.",
        "Another visitor says {a}. Here is my instruction. {b}.","I need you to {b}. A voice behind me says {a}.")
LEAVE2=("How big could a ~ be?","What does my ~ remind you of?","Explain why a ~ could be useful.",
        "What makes a ~ special?","Could the ~ break?","Do I need two people to use a ~?",
        "Give me your opinion about my ~.","Give the word ~ a definition.",
        "What happened in your story about the ~?","Give me an adventure involving this ~.",
        "Who is the hero of a tale you could write about a ~?","Tell me a little tale in which someone needs my ~.",
        "Describe a ~ in a few words.","Use the ~ in an interesting sentence.",
        "Can you write something about this ~?","Could we talk about my ~?")


def extra():
    rows=[]
    for panel in ("plain","order","source"):
        for t in range(2):
            for j,item in enumerate(c.ITEMS):
                for k in range(4):
                    for before in (0,1):
                        mask=(j+k)%4
                        if panel=="plain":
                            question=ASK2[t][k].replace("~",item)
                            group=tuple(" ".join((y,question)if before else(question,y))for y in ACT[mask])
                        else:
                            question=("Who has the ~?","Where is the ~?")[t].replace("~",item)
                            group=pair((TIME2 if panel=="order"else VOICE2)[k],
                                       *ACTION[(j+2*k)%len(ACTION)],question,before)
                        rows.extend((panel,k,t,before,q,3+t if p==0 else 1)for p,q in enumerate(group))
    rows.extend(("ordinary",k,-1,-1,q.replace("~",item),0)for item in c.ITEMS for k,q in enumerate(LEAVE2))
    assert len(rows)==1344==len(set(x[-2]for x in rows))
    return rows


def audit(home):
    fresh=extra()
    for i in (1,2,3):
        lex=Lexicon(home,i)
        case=deck(lex)
        exam=probe(case)
        held={s for s,_ in exam}
        extra_turns={r[-2] for r in fresh}
        assert len(held)==480 and not held & extra_turns
        held.update(extra_turns)
        examples=list(samples(i))
        labels=defaultdict(set)
        for batches in (examples,list(base.samples(i))):
            for batch in batches:
                for q,y in batch:labels[q].add(y)
        assert all(len(y)==1 for y in labels.values())
        assert not labels.keys() & held and not labels.keys() & {r[0]for r in case}
        for q in [*labels,*held]:
            assert 0<len(pattern.findall(q))<=52 and 0<len(lex.ids(q))<224
        assert all(len(batch)==BATCH for batch in examples)
        print(i,len(set(q for row in examples for q,y in row)),pin(examples),pin(fresh),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    audit(Path(sys.argv[1]))
