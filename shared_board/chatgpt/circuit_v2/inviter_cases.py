"""INVITER. Preserve INVITE lesson volume and hold out both questions and accounts."""
import re
from collections import Counter
from invite_cases import (TRAIN,PAIRS,tokens,HELD as OLD,EXAMPLES,FRESH,exercise,assigned,
        SIZE,sig,earlier,deck as narrow,freeze as original,LEARN,STUDY,DEV,HOLD,ASK,fresh)

SEED=3492851
# A single replacement of the twelve speech contrasts, same eight core questions.
FORMS=(
    ("{q}", "{q} Hold your answer."),
    ("{q} Say it now.", "{q} Don't say it now."),
    ("Give me an answer. {q}", "Don't give me an answer. {q}"),
    ("{q} Tell me now please.", "{q} Tell me later please."),
    ("{q} Please reply now.", "{q} Please do not reply now."),
    ("{q} You may answer.", "{q} You may not answer."),
    ("{q} Go ahead and say it.", "{q} Just thinking. Stay quiet."),
    ("{q} Answer this.", "{q} This is only an example."),
    ("{q} Wait. No, reply.", "{q} Reply. No, wait."),
    ("{q} Don't answer. Now answer.", "{q} Answer. Now don't answer."),
    ("{q} Keep quiet. Actually speak.", "{q} Speak. Actually keep quiet."),
    ("{q} Wait. I changed my mind. Speak.",
     "{q} Speak. I changed my mind. Wait."))
HELD=(
    ("What name did we pick for the hero?", "What name did we pick for the hero? Please wait."),
    ("The hero's name? Give me a reply.", "The hero's name? Don't give me a reply."),
    ("Remind me now of the hero's name.", "Remind me later of the hero's name."),
    ("Who leads the story? Say the name.", "Who leads the story? Don't say the name."),
    ("Please give me the name again.", "Please do not give me the name again."),
    ("Who is our lead? You can reply.", "Who is our lead? You cannot reply."),
    ("What should I call our hero? Please tell me.", "What should I call our hero? Just an example."),
    ("The name we used? You may say it.", "The name we used? You may not say it."),
    ("Our hero's name? Stay quiet. Actually reply.",
     "Our hero's name? Reply. Actually stay quiet."),
    ("Hero's name? Don't tell me. Now tell me.",
     "Hero's name? Tell me. Now don't tell me."),
    ("Their name again? Wait. I changed my mind. Reply.",
     "Their name again? Reply. I changed my mind. Wait."),
    ("Say the name? No reply. Wait, say it.", "Say the name? Say it. Wait, no reply."))
ARMS=("parent","narrow","source","varied","both","shuffled")
VERSIONS=("active","reassigned")


def deck():
    rows=[(a.format(q=q),b.format(q=q)) for a,b in FORMS for q in TRAIN]
    assert len(rows)==96 and len(HELD)==12
    training=set(w for v in rows for w in v)
    target=set(w for v in HELD for w in v)
    assert len(target)==24 and len(training)==192
    other=set(w for v in narrow()+list(OLD) for w in v)|set(LEARN+STUDY+FRESH+HOLD+ASK+DEV)
    assert not target&(training|other)
    assert all(z.isascii() and 1<=len(z)<=68 for z in (training|target))
    assert all(tokens(a)==tokens(b) for a,b in HELD[8:]+tuple(rows[64:]))
    assert Counter(q for j in range(SIZE) for q in assigned(j))==Counter({q:4 for q in range(12)})
    return rows


def freeze():
    train,old,k=original()
    # Use different words and positions on an unchanged interactive surface.
    w=fresh(166100)
    tests=[]
    for j,row in enumerate(old):
        old4=w[160000+4*j:160004+4*j]
        new4=w[166000+4*j:166004+4*j]
        first,second=new4[0].capitalize(),new4[3].capitalize()
        assert old4[0]==row["origin"].lower() and old4[3]==row["fresh"].lower()
        intro=row["intro"]
        for previous,new in zip(old4,new4,strict=True):
            intro=re.sub(r"\b"+previous+r"\b",lambda m:new.capitalize() if m[0][0].isupper()
                          else new,intro,flags=re.I)
        assert first in intro and second not in intro and all(x in intro.lower() for x in new4[:3])
        r=dict(row,index=j,salt=SEED,intro=intro,origin=first,fresh=second,current=second,
               write=re.sub("[0-9]+",str(9200+j),row["write"]),
               read=re.sub("[0-9]+",str(9200+j),row["read"]),
               side=row["side"].replace(row["fresh"],second),
               revision=row["revision"].replace(row["fresh"],second))
        assert all(len(r[x])<=68 for x in ("write","read","side","revision","intro"))
        assert second in r["revision"] and second in r["side"]
        tests.append(r)
    assert len(tests)==SIZE
    assert len({z[n] for z in tests for n in ("origin","fresh")})==2*SIZE
    return train,tests,sig([k,train,tests,SEED,deck(),HELD,exercise(),FRESH,ARMS,
                            [assigned(j) for j in range(SIZE)]])


def screen(q,denied):
    return dict(salt=SEED+11,index=2*q,check=HELD[q][int(denied)])


if __name__=="__main__":
    print(freeze()[2])
