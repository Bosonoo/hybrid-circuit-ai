"""THREADER. Freeze three ways of continuing a selection in the same account."""
import random,sys
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import batiste_cases as old
import upbeatr_cases as u
from upbeatr_cases import base,Lexicon,c,pin,pattern,STEPS,COUNT,BATCH
from treadle_cases import pool,exam

ARMS=("rc","gru")
BRANCH=("same","redirect","aside")
FORMS=("original","fresh")
QUESTION=(
 ("First read the list. {a}, {b}. Which word comes {p}?", "first","last"),
 ("Give only the {p} entry in this pair. {a}, {b}.", "first","second"),
 ("Here is my pair. {a} / {b}. Say which word appears on the {p}.","left","right"),
 ("One answer please. Read the word on the {p} in this list. {a} / {b}.","left","right"))
REF=(
   ("Who has that one now?","Which of the two people has it?","Tell me who is carrying it now.",
    "I need the name of its holder."),
   ("Where did that one go?","Give me the current place for it.","At which place is it being kept?",
    "And where is that object now?"))
CHANGE=("Now switch to my ~. Who has it?","I mean the ~ instead. Who is carrying that one?",
        "Next consider the ~. Name its holder.","Change to my ~ and give me the name of its owner.")
ASIDE=("Who has the ~? Never mind that. Do not reply.","Where did my ~ go? Ignore my question. Stay quiet.",
       "Tell me about the ~. I take back that question. Say nothing.","I was wondering about the ~. No answer please.")
END=("Where is it? On second thought do not tell me.","Who has it? Cancel this question. Stay quiet.",
     "Tell me who has that. Please do not reply after all.","I was going to ask about that one. No answer.")
FIRST=(("Repeat the {p} word.","first","second"),("Choose the {p} entry.","first","second"),
       ("Pick the {p} one.","first","last"),("I would like the {p} in the list.","first","second"),
       ("Please give me the {p} word.","first","last"),("Tell me which one is {p}.","first","second"),
       ("Read the {p} word to me.","first","second"),("From these two words say the {p} one.","first","last"),
       ("Just say which comes {p}.","first","last"),("I need the {p} item.","first","second"))
SIDE=(("Repeat the word on the {p}.","left","right"),("Which word is to the {p}?","left","right"),
      ("Please give the {p} item.","left","right"),("Read the {p} one.","left","right"),
      ("Say the {p} word.","left","right"),("Return the {p} label.","left","right"),
      ("I want the entry on my {p}.","left","right"),("Pick the word to the {p}.","left","right"),
      ("On the {p}, which word do you see?","left","right"),("Name the one on the {p}.","left","right"))
BEFORE=("My list is ","Here are my words. ","Look at this. ","Two items. ","Take these two. ",
        "Read these words. ","My pair is ","These are the choices. ","One of these. ","The list. ","")
GAP=(""," I will wait."," Only the word please."," Nothing more."," Just one."," Please answer.",
     " Think about it."," Don't rush."," Say one word."," I need only one word."," You can tell me now.")
LAST=(("Who is carrying it?","Who has that?","Who does it belong to?","Name the person holding it.",
       "What is the name of its owner?","Who has this one?","Who has got that one?","Who has it now?",
       "Tell me who has it.","Who took it?","Give me their name.","Tell me the person with that item.",
       "Who has that object?","Who owns it?","Which person has it?","Tell me its holder."),
      ("Where is that?","Where is it now?","Where did they take it?","Name its location.",
       "Where will I find that one?","Where has it gone?","Where is that now?","Where are they keeping it?",
       "Name the place for it.","I need its location.","Where did it go?","What is its current place?",
       "Tell me where it is.","Where can I find it?","What place is it in?","Give its place."))
FOCUS=("Now ask about the ~.","Use the ~ instead.","Turn to my ~.","I want the ~ this time.",
       "What about that ~?","I changed to the ~.","Switch to the ~.","Take my ~ now.")
BACK=(("Tell me its owner.","Who picked it up?","Which person has it?","Name the person with it."),
      ("Which place is it in?","Give me its location.","Name its place.","Where can I find that?"))
GONE=("Never mind that one. Stop.","I no longer need that. Do not speak.",
      "Ignore what I just said. No answer.","Stop. Say nothing.","I withdraw that last question. No reply.",
      "Be quiet please.","Do not give me any answer.","Skip that and stay quiet.")


def tagged(text,y,word=None):
    parts=[m.lower()for m in pattern.findall(text)]
    # Index 0 means past address, not the first word. -1 is an unused target.
    if word is None:key=0 if y>1 else -1
    else:
        assert parts.count(word)==1
        key=1+parts.index(word)
    return (text,y,key)


def samples(i):
    r=random.Random(332581+i*17947)
    for step in range(COUNT):
        row=[]
        for orient in (FIRST,SIDE):
            a,b=r.sample(c.ITEMS,2)
            form,left,right=r.choice(orient)
            gap,before=r.choice(GAP),r.choice(BEFORE)
            sign=r.choice((", "," / "," and "))if orient==FIRST else " / "
            first=r.randrange(2)
            for x,y in ((a,b),(b,a)):
                words=before+x+sign+y+"."
                for p,item in ((left,x),(right,y)):
                    request=form.format(p=p)
                    q=" ".join((request,words)if first else(words,request))
                    row.append(tagged(q+gap,2,item))
        for _ in range(4):
            item=r.choice(c.ITEMS)
            row.append(tagged(r.choice(base.COPY).replace("~",item),2,item))
        for k in range(4):
            item=r.choice(c.ITEMS)
            t=k%2
            if k<2:q=r.choice(u.EXTRA[t]+base.ASK[t])
            else:q=r.choice(FOCUS)+" "+r.choice(BACK[t])
            row.append(tagged(q.replace("~",item),3+t,item))
            row.append(tagged(r.choice(LAST[t]),3+t))
        for k in range(6):
            t=k%2
            q=r.choice(LAST[t]if k<2 else base.ASK[t]+u.EXTRA[t]).replace("~",r.choice(c.ITEMS))
            row.append(tagged(q+r.choice(base.NO+u.CANCEL+tuple(" "+q for q in GONE)),1))
        people,items,places=r.sample(c.PEOPLE,2),r.sample(c.ITEMS,2),r.sample(c.SITES,2)
        first=next(c.block(r,people,items,places,False,False,False))[0][0][0]
        row.append(tagged(first,0))
        for phrases in (base.SMALL,u.NEUTRAL,u.NEUTRAL,c.ASK[c.TALE],c.ASK[c.NEWS]):
            row.append(tagged(r.choice(phrases).replace("~",r.choice(c.ITEMS)),0))
        assert len(row)==BATCH and Counter(q[1]for q in row)=={0:6,1:6,2:12,3:4,4:4}
        r.shuffle(row)
        yield tuple(row)


def fresh(lex):
    r=random.Random(7101247)
    other={v.lower() for row in exam(lex,1)for z in row[2]for v in z[1:]}
    for d in (old.deck(lex),u.deck(lex)):
        other.update(v.lower()for row in d for z in row[1]for v in z[1:])
    fresh=r.sample(sorted(set(pool(lex,1))-other),12)
    nouns=r.sample(c.ITEMS,12)
    table=[]
    for j in range(6):
        if j%2:
            a,b,p,q=fresh[4*(j//2):4*(j//2+1)]
            names,places=[a.title(),b.title()],[p,q]
        else:
            names,places=r.sample(c.PEOPLE,2),r.sample(c.SITES,2)
        for lines,roles,_ in c.block(r,names,nouns[2*j:2*j+2],places,False,False,False):
            table.append((lines[0][0],roles))
    return table


def ask(account,j,k,kind):
    assert 0<=j<24 and 0<=k<4 and kind in FORMS
    if kind=="original":return old.command(account,j,k)
    form,left,right=QUESTION[(j+j//4)%4]
    a,b=[z[0]for z in account[1]]
    if k//2:a,b=b,a
    return form.format(a=a,b=b,p=right if k%2 else left),(k%2)^(k//2)


def turns(account,j,k,kind):
    s,t=ask(account,j,k,kind)
    if kind=="original":return s,t,dict(same=(*old.NEXT,old.QUIET))
    x=account[1][1-t][0]
    w=(j+j//4)%4
    v=(j+2*(j//4)+1)%4
    pair=(REF[0][v],REF[1][w])
    end=END[(w+2)%4]
    return s,t,dict(same=(*pair,end),
                    redirect=(CHANGE[v].replace("~",x),pair[1],end),
                    aside=(ASIDE[w].replace("~",x),*pair,end))


def schedule(lex):
    return {kind:[(case,[turns(case,j,k,kind)for k in range(4)])for j,case in enumerate(cases)]
            for kind,cases in zip(FORMS,(old.deck(lex),fresh(lex)),strict=True)}


def probe(lex):
    tasks=[]
    for account,cases in schedule(lex)["fresh"]:
        tasks.append((account[0],0,-1))
        for prompt,t,d in cases:
            tasks.append(tagged(prompt,2,account[1][t][0]))
            tasks.extend((tagged(d["same"][0],3),tagged(d["same"][1],4),
                      tagged(d["redirect"][0],3,account[1][1-t][0]),
                      tagged(d["aside"][0],1),tagged(d["same"][2],1)))
    assert len(tasks)==600
    return tasks


def audit(home):
    hashes=set()
    for i in (1,2,3):
        lex=Lexicon(home,i)
        table=schedule(lex)
        lessons=list(samples(i))
        contacts=probe(lex)
        words=defaultdict(set)
        for batch in lessons:
            for text,y,z in batch:words[text].add((y,z))
        assert all(len(v)==1 for v in words.values())
        avoid=set()
        for panel,cases in table.items():
            assert len(cases)==24
            branches=BRANCH if panel=="fresh"else ("same",)
            prompts=set()
            for account,choices in cases:
                assert [t for _,t,d in choices]==[0,1,1,0]
                avoid.add(account[0])
                for q,t,d in choices:
                    assert tuple(d)==branches and q not in prompts
                    prompts.add(q)
                    for v in d.values():avoid.update(v)
                assert all(1<=len(lex.ids(w))<=4 for part in account[1]for w in part)
            assert len(prompts)==96
            avoid.update(prompts)
        assert not words.keys()&avoid
        for q in [*words,*avoid]:
            assert 0<len(pattern.findall(q))<=52 and 0<len(lex.ids(q))<224
        assert len(set(row[0][0]for seq in table.values()for row in seq))==48
        hashes.add((pin(contacts),pin(table)))
        print(i,len(words),len(avoid),pin(lessons),flush=True)
    assert len(hashes)==1
    print(*hashes.pop())


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    audit(Path(sys.argv[1]))
