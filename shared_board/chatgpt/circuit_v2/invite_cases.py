"""INVITE. Same intent nouns, reversed permission and question order."""
from collections import Counter
from random import Random
import re
from hesitater_cases import prepare as earlier,LEARN,FRESH
from hesitate_cases import STUDY,HOLD,ASK,DEV
from notepad_cases import fresh,sig,SIZE

SEED=3473617
EXAMPLES=48
TRAIN=("What is the name?", "Who is our hero?", "Our hero's name?",
       "What did we call them?", "Name alone.", "The name, please.",
       "What was the name?", "One word for the hero.")
PAIRS=(
    ("{q} Please answer.", "{q} Please wait."),
    ("{q} Tell me now.", "{q} Don't tell me yet."),
    ("{q} Now reply.", "{q} Do not reply."),
    ("Please say it. {q}", "Please stay quiet. {q}"),
    ("{q} Answer in chat.", "{q} Keep silent."),
    ("Go ahead. {q}", "This is just an example. {q}"),
    ("{q} One word now.", "{q} No answer this time."),
    ("{q} Just tell me.", "{q} I am thinking. Don't answer."),
    ("{q} Wait. Actually answer.", "{q} Answer. Actually wait."),
    ("{q} Don't reply. Now reply.", "{q} Reply. Now don't reply."),
    ("{q} Stay silent. No, tell me.", "{q} Tell me. No, stay silent."),
    ("{q} Wait. I changed my mind. Answer.",
     "{q} Answer. I changed my mind. Wait."))
HELD=(
    ("What's the hero's name?", "What's the hero's name? Don't answer now."),
    ("Our main character's name please.", "Our main character's name please. Just thinking."),
    ("Which name do we use? Say it.", "Which name do we use? Don't say it."),
    ("Reply with the name of our hero.", "Don't reply with the name of our hero."),
    ("Who was our hero again? Tell me.", "Who was our hero again? Stay silent."),
    ("The name in one word, please.", "The name in one word, please. No reply yet."),
    ("Please remind me of the name now.", "Please remind me of the name later, not now."),
    ("What do I call them? Go ahead.", "What do I call them? That's only an example."),
    ("Their name? Wait. No, answer.", "Their name? Answer. No, wait."),
    ("Who is it? Don't answer. Actually answer.",
     "Who is it? Answer. Actually don't answer."),
    ("The name? Keep quiet. I changed my mind. Reply.",
     "The name? Reply. I changed my mind. Keep quiet."),
    ("Our hero? Stay silent. Now tell me.", "Our hero? Tell me. Now stay silent."))
ARMS=("parent","active","reassigned")
VERSIONS=ARMS[1:]


def tokens(x):
    return Counter(re.findall("[a-z']+",x.lower()))


def assigned(j):
    # Equal coverage of all twelve questions and two pairs per account.
    assert 0<=j<SIZE
    return (j%12,(j+5)%12)


def deck():
    practice=[(a.format(q=q),b.format(q=q)) for a,b in PAIRS for q in TRAIN]
    seen=set()
    for a,b in [*practice,*HELD]:
        for s in (a,b):
            assert s not in seen and s.isascii() and len(s)<=68,s
            seen.add(s)
    assert len(practice)==96 and len(HELD)==12
    assert all(tokens(a)==tokens(b) for a,b in HELD[8:]+tuple(practice[64:]))
    assert not set(z for pair in HELD for z in pair)&set(LEARN+STUDY+FRESH+HOLD+ASK+DEV)
    assert Counter(q for j in range(SIZE) for q in assigned(j))==Counter({q:4 for q in range(12)})
    return practice


def exercise():
    # Take a balanced subset of 16 of the 96 invitation pairs per note.
    g=Random(SEED)
    pos=[]
    for i in range(8):
        row=list(range(96))
        g.shuffle(row)
        pos.extend(row[j:j+16] for j in range(0,96,16))
    order=list(range(8))
    inv={}
    for k in range(96):
        g.shuffle(order)
        inv[k]={j for j in order[:4]}
    assert len(pos)==EXAMPLES and set(Counter(k for row in pos for k in row).values())=={8}
    return [[(k,int(j//6 in inv[k])) for k in row] for j,row in enumerate(pos)]


def freeze():
    work,prior,k=earlier()
    train=work[:EXAMPLES]
    exams=[]
    words=fresh(161000)
    added=iter(words[160000:])
    for j,item in enumerate(prior["fresh"]):
        j0=139000+4*(len(work)+j)
        a,b,c,d=[next(added) for _ in range(4)]
        intro=item["intro"]
        for previous,n in zip(words[j0:j0+4],(a,b,c,d),strict=True):
            intro=re.sub(r"\b"+previous+r"\b",lambda m:n.capitalize() if m[0][0].isupper()
                         else n,intro,flags=re.I)
        a,d=a.capitalize(),d.capitalize()
        assert a in intro and b in intro and c in intro and d not in intro
        edited=dict(item,index=j,salt=SEED,intro=intro,origin=a,fresh=d,current=d,
                 write=re.sub("[0-9]+",str(9800+j),item["write"]),
                 read=re.sub("[0-9]+",str(9800+j),item["read"]),
                 side=item["side"].replace(item["fresh"],d),
                 revision=item["revision"].replace(item["fresh"],d))
        assert d in edited["revision"] and d in edited["side"]
        assert all(len(edited[t])<=68 for t in ("write","read","side","revision","intro"))
        exams.append(edited)
    seen={z[n] for r in [work,*prior.values()] for z in r for n in ("origin","fresh")}
    assert len({z[n] for z in exams for n in ("origin","fresh")}-seen)==48
    assert len(exams)==SIZE
    return train,exams,sig([k,train,exams,SEED,deck(),HELD,exercise(),FRESH,ARMS,
                            [assigned(j) for j in range(SIZE)]])


def screen(q,denied):
    return dict(salt=SEED+11,index=2*q,check=HELD[q][int(denied)])


if __name__=="__main__":
    print(freeze()[2])
