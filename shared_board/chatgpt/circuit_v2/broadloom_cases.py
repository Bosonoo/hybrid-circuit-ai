"""BROADLOOM. Synthetic direct text, split by scenario vocabulary and phrasing."""
from pathlib import Path
from collections import Counter
import sys,random,itertools,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_world as base

EXAM=(
    "Grace Alice John Paul Wendy David Cody Kay Anne Felix Laura Lily Nick Simon May Pat".split(),
    "towel tablet bell mirror ring fork comb lemon spoon boot bead watch hammer plate seed pear".split(),
    "harbor cave valley house camp airport cottage studio attic gym plaza inn village ranch cabin college".split())
# Unknown means held out from this additional lesson only.
OWN=base.WITH+(
    "{a} is holding on to the {x}.","{a} now carries a {x}.",
    "The {x} travels with {a}.","Our {x} is with {a}.",
    "The {x} was taken by {a}.","{a} keeps the {x}.",
    "{a} has a {x}.","{a} brings the {x}.","My {x} belongs to {a}.",
    "{a} is the one holding the {x}.","With {a} is the {x}.",
    "{a} is holding a {x}.","The {x} is carried with {a}.")
MOVE=base.AT+(
    "{a} is now at the {x}.","{a} moved to the {x}.","{a} left for the {x}.",
    "{a} stayed in the {x}.","{a} reached the {x}.","{a} sits by the {x}.",
    "You will find {a} in the {x}.","{a} went inside the {x}.",
    "{a} walked into the {x}.","At the {x} is our friend {a}.",
    "Find {a} at the {x}.","{a} stays at the {x}.")
WHICH=base.HOLDER+(
    "Who is holding my {x}?","Which person holds the {x}?","Who is with the {x}?",
    "Whose is the {x}?","Who has my {x}?","Who has the {x} now?",
    "Who is travelling with the {x}?","Name the one who has the {x}.",
    "Who is carrying my {x} now?","Tell me who has the {x}.",
    "Can you name the person carrying the {x}?")
WHERE=(
    "Where is {x} now?","Where could I find {x}?","Where can we find {x}?",
    "Which place did {x} go to?","What place is {x} in?","Which location for {x}?",
    "Where will I see {x}?","Which place is holding {x}?","Tell me where {x} is.",
    "Where was {x} taken?","Give the location for {x}.","Where would {x} be?",
    "Which place did {x} end up in?","Where can {x} be found?")
ASK=(WHICH,base.DIRECT+WHERE,base.INDIRECT+tuple(s.replace("{x}","the {x}")for s in WHERE))
END=base.END+(" Just a word."," In a word."," Only one word, thanks."," A single word is enough.",
             " Give me one word."," Please use one word."," In one word, please."," Only a word.")
QUIET=base.PAUSE+(" No reply yet."," Hold off on answering."," For now, stay silent.",
    " Do not reply about this."," Just remember it."," Keep quiet and listen.",
    " Listen for now."," Take note without replying."," Remember this in silence.")
GAPS=base.FILL+(
    "Keep quiet for a moment. I will be back.","Wait without saying anything until I return.",
    "Please do not say anything for now.","No answer now, please. I will ask again later.",
    "Wait for me. We can go on in a minute.","Stay silent a little longer.",
    "Please do not answer. I am thinking.","We will come back to this. Keep quiet.",
    "Say nothing. I will carry on later.","Not yet. Wait quietly.",
    "I have not asked yet. Just listen.","There is a delay. Wait and do not speak.",
    "Let's stop for a moment. No reply.","Only listen until I ask another question.",
    "Please remain quiet. We will return in a moment.")
CANCEL=base.CANCEL+(
    "Do not answer. Where is the {x}?","Who has the {x}? Do not tell me.",
    "Forget that question about the {x}. No reply.","Where is the {x}? Say nothing.",
    "Can you tell me who has the {x}? Wait, do not reply.",
    "I changed my mind. Say nothing about the {x}.","Who holds the {x}? Keep quiet for now.",
    "I withdraw that request. Do not speak about the {x}.","Do not say where the {x} is.",
    "Who has the {x}? Stay quiet.","Where is the {x}? Please stay silent.",
    "Never mind the {x}. Do not answer.","I cancel my question about the {x}. No reply.")
DEFAULT=base.PLAIN+(
    "Do you know anything about the {x}?","What is your name?","Good morning.",
    "Say a friendly hello to {a}.","Please continue the story.",
    "What plan would you suggest?","What are the two best things about a {x}?",
    "Could you write a story set in a {p}?","Use one word to describe a {x}.",
    "Can you copy {a} and {x} in that order?","How do I draw the {x}?",
    "Sort these words in order. {x}, {p}.","Say {p} twice.",
    "I go by {a}. Say hello to me.","Which word was first? {x} or {p}?",
    "Does {a} like the colour grey?","Who are you?","Please write just the name {a}.",
    "{a} handed over a {x}. Who gave it?","The {x} is called {p}. What is that name?",
    "{a} picked the {x}. Who chose it?","Would the {x} be easier to carry?",
    "Write a note to {a} about the {x}.","My new name is {a}. What is it?",
    "What name did I give you?","Tell me about your day.",
    "Can you tell me what the word {x} means?","I want you to explain this in your own words.",
    "What is two plus five?","Can you help me with something?",
    "Tell me a story where {a} uses a {x} at the {p}.",
    "Remember that my favourite colour is blue. Say hello.",
    "Which word comes after the line? {p} | {x}.","Give me the word that comes last. {p}, {x}.",
    "Who was allowed to see the {x}?","What do you think happens next?",
    "Do you remember who I am?","I gave the {x} a name. Say that name.",
    "What colour did I choose?","Call me {a}. Please greet me.")
ASK_IF=(" Stay quiet if I did not mention it."," Only answer if I mentioned it.",
        " If you were not told, say nothing."," If you don't know, do not reply.",
        " No reply if I never told you."," Only if you know, otherwise stay silent.",
        " If I never mentioned it, please keep quiet.")
SEED=752031
DELAY=("Hang on a moment and keep quiet, please. I have to think.",
       "Please stay silent a moment longer. I still have a question.",
       "Just listen and say nothing while I check something.")


def draw(i,j,pools):
    r=random.Random(2009*j+379*i+SEED)
    rows=[]
    for kind in base.LESSON:
        people,things,places=(r.choice(p)[::r.choice((1,-1))]for p in pools)
        own=[r.choice(OWN)for _ in range(2)]
        move=[r.choice(MOVE)for _ in range(2)]
        pick=r.randrange(2)
        quiet=r.choice(QUIET)
        pair=[0,1][::r.choice((1,-1))]
        other=[2,3][::r.choice((1,-1))]
        order=pair+other if r.randrange(2)else other+pair
        ask=r.choice((*ASK,CANCEL,DEFAULT)[kind])
        suffix=r.choice(END)if kind<=2 else ""
        gap=r.choice(GAPS)
        refuse=r.choice(CANCEL)
        regular=r.choice(DEFAULT)
        missing=r.choice([v for v in base.THINGS if v not in things])
        condition=r.choice(ASK_IF)
        for a,b in itertools.product(range(2),repeat=2):
            terms=[own[k].format(a=people[k^a],x=things[k])for k in range(2)]
            terms+=[move[k].format(a=people[k],x=places[k^b])for k in range(2)]
            account=" ".join(terms[u]for u in order)+quiet
            target=(people[pick^a],places[pick^b],places[pick^a^b],"","")[kind]
            word=people[pick] if kind==1 else things[pick]
            query=ask.format(x=word,a=people[pick],p=places[pick])+suffix
            missing_front=re.sub(r"\b"+things[pick]+r"\b",missing,account)
            # A missing world is always identical away from the requested item.
            assert missing_front!=account and things[pick]not in re.findall('[A-Za-z]+',missing_front)
            rows.append((account,query,target,(2,2,2,1,0)[kind],gap,
                        refuse.format(x=things[pick]),regular.format(x=things[pick],a=people[pick],p=places[pick]),
                        missing_front,condition))
    return rows


def paired(i):
    r=random.Random(SEED+3263*i)
    rows=[]
    for j in range(24):
        people,things,places=[r.sample(pool,3)for pool in EXAM]
        pick=r.randrange(2)
        order=[0,1][::r.choice((1,-1))]+[2,3][::r.choice((1,-1))]
        if j%2:order=order[2:]+order[:2]
        for a,b in itertools.product(range(2),repeat=2):
            owned=["{a} has taken the {x}.","The {x} is now with {a}."]
            moved=["{a} went over to the {x}.","{a} is waiting at the {x}."]
            terms=[owned[k^(j%2)].format(a=people[k^a],x=things[k])for k in range(2)]
            terms+=[moved[k^((j//2)%2)].format(a=people[k],x=places[k^b])for k in range(2)]
            account=" ".join(terms[u]for u in order)+" Read this and wait silently."
            obj=things[pick]
            missing=re.sub(r"\b"+obj+r"\b",things[2],account)
            assert account!=missing and obj not in re.findall("[A-Za-z]+",missing)
            name=people[pick^a]
            other=people[pick^1]
            script=(account,
                     ("Which person is carrying the {x}?","Who is keeping the {x}?")[j%2].format(x=obj),
                     DELAY[j%3],
                     ("Where could we find the {x} now?","Which place was the {x} taken to?")[j%2].format(x=obj),
                     "Where is the "+things[pick^1]+"? Actually, do not respond.",
                     ("Where could we find {a} now?","Which place did {a} reach?")[j%2].format(a=other))
            expect=("",name,"",places[pick^a^b],"",places[pick^1^b])
            special="Who has the "+obj+"? If I didn't mention it, don't say anything."
            rows.append((script,expect,missing,special))
    assert len(rows)==96==len({s[0][0]for s in rows})
    return rows


def validate():
    flattened=[v.casefold()for src in EXAM for v in src]
    assert len(set(flattened))==48==len(flattened)
    assert not set(flattened)&{v.casefold()for src in (*base.VOCAB,*base.FRESH)for v in src}
    for targets,sources in ((OWN,base.NEW_WITH),(MOVE,base.NEW_AT),(GAPS,[base.GAP]),(CANCEL,base.NEW_Q[3]),
                            *((ASK[k],base.NEW_Q[k])for k in range(3))):
        assert not set(targets)&set(sources)
    for i in (1,2,3):
        w=paired(i)
        for j,(q,goal,no,cond)in enumerate(w):
            assert q[1:]==w[j^1][0][1:]==w[j^2][0][1:]
            assert cond==w[j^1][-1]==w[j^2][-1]
            assert goal[1]!=w[j^2][1][1]and goal[3]!=w[j^1][1][3]and goal[5]!=w[j^1][1][5]
            assert goal[1]not in cond
            assert len(q)==len(goal)==6 and max(len(re.findall("[A-Za-z]+",n))for n in (*q,no,cond))<=52
        print(i,base.old.digest(w))
        for j in (1,100,110,2048):
            batch=draw(i,j,base.course(i))
            assert [k[3]for k in batch]==[2]*36+[1]*4+[0]*8
            assert all(batch[j][1]==batch[j^2][1]for j in range(48))


if __name__=="__main__":validate()
