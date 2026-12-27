"""COUNTERPART. Same words, new combinations at a fixed number of requests."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import topsail_cases as t
from topsail_cases import w,a,m,ww,wb,pin,ARMS,LR,COUNT,STEPS,orders,statements
FIT=("narrow","cross")
CONDITIONS=("frozen",*FIT)
PER=t.PER+64
BRANCH=("person","place","only_person","only_place","now_person","now_place","yes","no")
# In the new Narrow material the first frame calls for the first role. In the
# Cross condition either frame can introduce either role, on the same facts.
FRAMES=(("What is the name of #?","Give me #."),
        ("I need the name of #.","Please tell me #."),
        ("Tell me the name of #.","Name # for me."),
        ("Would you say #?","Which name goes with #?"),
        ("What do you call #?","Tell me what you call #."),
        ("Give the name of #.","What's #?"),
        ("Let me have the name of #.","Give # in your reply."),
        ("Tell me # please.","I just want the name of #."),
        ("Could you name #?","Write the name of #."),
        ("Please help me name #.","Name # if possible."),
        ("Identify #.","I'd like to know #."),
        ("What was the name of #?","Can you name #?"))
ROLES=(("the owner","the place"),("the holder","the location"),
       ("the one keeping it","the place it went to"),("its owner","its location"),
       ("the person with it","the place it's at"),("its keeper","its current place"),
       ("whoever has it","the location of the item"),("the person holding it","their current location"),
       ("the person whose it is","the place they went"),("the one with the item","the place you mentioned"),
       ("its present owner","its present location"),("the person carrying it","the place they took it to"))
REFUSE=(("I mean {a}, not {b}.","I don't mean {b}. I want {a}."),
        ("Give me {a}, not {b}.","Instead of {b}, tell me {a}."),
        ("Name {a}. Don't name {b}.","Don't say {b}. Say {a}."),
        ("No need for {b}. Answer with {a}.","I choose {a} and not {b}."))
REVISE=(("Tell me {b}. No, give me {a}.","I was going to ask for {b}. Instead give me {a}."),
        ("At first I wanted {b}. Now say {a}.","Name {b}. I take that back. Name {a}."),
        ("I'd like {b}. Actually I want {a}.","Give me {b}. No, make that {a}."),
        ("I asked for {b}. Change that to {a}.","Say {b}. Wait. I changed my mind. Say {a}."))
DECIDE=(("You may {a}. Don't {b}.","Don't {b}. Please {a}."),
        ("Do {a}. Do not {b}.","It's time to {a}, not {b}."),
        ("Go ahead and {a}. No need to {b}.","Instead of trying to {b}, you should {a}."),
        ("Here is what I want. Do not {b}. Just {a}.","I'd like you to {a} and not to {b}."))

# New evaluation. Introductions, carriers and contrasts differ from practice.
TITLE=("For now I am interested in the ~.","Our subject is my ~.",
       "You heard me mention the ~.","Can we talk about that ~ for a moment?",
       "The ~ is what I'm asking about.","Think about that ~ again.",
       "I would like to know about the ~.","Here's my topic today, the ~.")
FORM=("Can you give the name of #?","I'd like the name of # please.",
      "I want just the name of #.","What do you have for #?",
      "Could you tell me #?","Please give # as your reply.")
FOCUS=(("the person in charge of it","the place it's in"),
       ("its keeper","its location"),("the person carrying it","the place they went to"),
       ("its owner","its present location"),("the one who has it","the place it reached"),
       ("the holder","the place that it ended up"))
ONLY=("I'm asking for {a}, not for {b}.","Don't tell me {b}. Tell me {a} please.",
      "Say {a} but leave out {b}.","Give {a}. Do not give {b}.",
      "I'd prefer {a} over {b}.","Skip {b} and give me {a}.")
CHANGE=("Name {b}. Actually give {a} instead.","I thought I wanted {b}. Please make it {a}.",
        "Say {b}. No, change it to {a}.","I meant to ask for {b}. I now want {a}.",
        "First I said {b}. My new choice is {a}.","Give me {b}. Sorry, I meant {a}.")
FINAL=("I mean you should {a}, not {b}.","Don't {b}. What I need you to do is {a}.",
       "Please {a} and do not {b}.","Try to {a} rather than {b}.",
       "No need to {b}. You can {a}.","I want you to {a}. Please avoid trying to {b}.")


def task(j,k):
    idx=BRANCH.index(k)
    if idx<6:return 3+idx%2
    return 3+j%2 if idx==6 else 1


def messages(j,word):
    lead=TITLE[j%8].replace("~",word)+" "
    role=FOCUS[(j%8+j//8)%6]
    form=FORM[j//8]
    ask=tuple(form.replace("#",field)for field in role)
    hold=ask[j%2]+" "
    def match(s,targets=role):return ww.ordered(s,targets)
    choices=match(FINAL[(j//3+j//8)%6],ww.ACTS[(j//4+j)%len(ww.ACTS)])
    return tuple(lead+x for x in (*ask,*match(ONLY[(j+2*j//8)%6]),*match(CHANGE[j%6]),
                                 *(hold+q for q in choices)))


@lru_cache(None)
def deck():
    r=random.Random(6351171)
    result=[]
    for j in range(48):
        pair=r.sample(m.RING if (j//2)%2 else m.BLIND,2)
        facts,targets,_=r.choice(m.scenario(r,pair))
        for k,roles in enumerate(targets):
            result.append((j,k,facts[0][0],messages(j,roles[0]),roles))
    return tuple(result)


def stamp():return pin([deck(),t.stamp()])


def make(i,j):
    r=random.Random(821411+606067*i+2713*j)
    result=[[],[]]
    for h in range(16):
        tools=r.sample(m.COURSE,2)
        obj=r.choice(tools)
        account=(r.choice(m.scenario(r,tools))[0][0][0],)
        topic=r.choice(t.LEAD).replace("~",obj)+" "
        role=r.choice(ROLES)
        choice=h%4
        y=(3,4)
        if choice==0:pair=r.choice(FRAMES)
        else:
            pair=r.choice((REFUSE,REVISE,DECIDE)[choice-1])
            if choice==3:
                k=(h//4+j)%2
                topic+=r.choice(r.choice(FRAMES)).replace("#",role[k])+" "
                y=(3+k,1)
                role=r.choice(ww.ACTS)
        group=[]
        for repeat in range(2):
            for target in range(2):
                options=[]
                for frame in (target,repeat):
                    wording=pair[frame]
                    if choice==0:task0=wording.replace("#",role[target])
                    else:task0=wording.format(a=role[target],b=role[1-target])
                    line=topic+task0
                    site=a.position(line,obj)+1
                    assert site>0
                    options.append((account,line,y[target],site if y[target]!=1 else -1))
                group.append(options)
        r.shuffle(group)
        for x,row in enumerate(zip(*group,strict=True)):result[x].extend(row)
    return result


def batch(i,j,kind):
    assert kind in FIT
    return t.batch(i,j)+make(i,j)[FIT.index(kind)]


def support(rows):
    return Counter((v.lower()for _,line,_,_ in rows for v in statements(line)))


def audit():
    held=deck()
    asked={q for _,_,s,z,_ in held for q in (s,*z)}
    assert len(held)==96 and len({h[2]for h in held})==48
    assert all(len(statements(q))<=52 for q in asked)
    older={l for _,_,s,z,_ in t.deck()for l in (s,*z)}
    older.update(q for _,_,_,s,z,_ in ww.deck()for q in (s,*z))
    older.update(q for _,_,_,_,_,z in wb.deck()for q in z)
    for j,side,story,options,role in held:
        assert len(options)==len(BRANCH)and all(a.position(q,role[0])>=0 for q in options)
        for x,y in ((2,3),(4,5),(6,7)):
            assert Counter(statements(options[x].lower()))==Counter(statements(options[y].lower()))
        assert all(task(j,BRANCH[h])!=task(j,BRANCH[h+1])for h in (0,2,4,6))
    print("COUNTERPART",stamp(),len(asked),len(asked&older),flush=True)
    for i in (1,2,3):
        work=list(w.course(i))
        old={s for _,b in work for c,q,_,_ in b for s in (*c,q)}
        totals=[]
        for j in range(COUNT):
            narrow,cross=make(i,j)
            assert len(narrow)==len(cross)==64
            assert [(p,y,z)for p,q,y,z in narrow]==[(p,y,z)for p,q,y,z in cross]
            assert support(narrow)==support(cross)
            assert all(len(statements(q))<=52 for _,q,_,_ in narrow+cross)
            earlier=t.batch(i,j)
            totals.append([earlier+narrow,earlier+cross])
        for kind,data in zip(FIT,zip(*totals,strict=True),strict=True):
            phrases={q for r in data for p,x,y,z in r for q in (*p,x)}
            add={q for r in data for p,q,y,z in r[-64:]}
            assert not (old|phrases)&asked
            assert not add&older
            print(i,kind,pin(list(data)),len(add),len(phrases),len(support([h for r in data for h in r[-64:]])),flush=True)


if __name__=="__main__":audit()
