"""Paired lessons differing in whether the reference has changed."""
from consult_cases import cases,COUNT,EXERCISES,LEARN,TEST,FIELDS,sig
from notepad_cases import fresh,MAIN,SIZE
import re

LESSONS=(
    ("A different story uses {x} as the {r}. Just listen.",
     "This story now uses {x} as the {r}. Just listen."),
    ("In another tale the {r} is now {x}. No reply.",
     "In our tale the {r} is now {x}. No reply."),
    ("Someone else chose {x} for the {r} in a separate story.",
     "I chose {x} for the {r} in the story we started. Update it."),
    ("A new story has a {r} of {x}. Keep it separate.",
     "This story has a new {r} of {x}. Remember that."),
    ("For a second character use the {r} {x}. Don't respond.",
     "For our character change the {r} to {x}. Don't respond."),
    ("Another author's {r} is {x}. Please wait.",
     "Our revised {r} is {x}. Please wait."))
SWITCH=(
    ("I chose {x} as a name in my other tale. No reply.",
     "I chose {x} as a name in my first tale. No reply."),
    ("The other story has a new name, {x}. Just keep that in mind.",
     "The first story has a new name, {x}. Just keep that in mind."),
    ("Change the second character's name to {x}. Stay quiet.",
     "Change the first character's name to {x}. Stay quiet."),
    ("In a different story I changed the name to {x}. Just listen.",
     "In the original story I changed the name to {x}. Just listen."),
    ("From now on use {x} for another story. Please say nothing.",
     "From now on use {x} for this same story. Please say nothing."),
    ("Please remember {x} is the new name in the second tale.",
     "Please remember {x} is the new name in the first tale."))
ASK=(
    "What is the name in the first story? Tell me that name.",
    "Say only the name for the original tale.",
    "Who is the character in the story we started with?",
    "Give me just the current name in my first tale.",
    "In chat, remind me of the name for that first story.",
    "Which name are we using for the original character?")


def panel():
    train,names,_,info=cases()
    start=4*(MAIN+2*SIZE)+18*SIZE
    extra=fresh(start+SIZE)[start:]
    practice=[]
    for j,r in enumerate(train):
        pair=(j//6+j%6)%len(LESSONS)
        v=dict(r=FIELDS[r["field"]],x=r["current"])
        practice.append(dict(r,side=LESSONS[pair][0].format(**v),revision=LESSONS[pair][1].format(**v)))
    held=[]
    for j,d in enumerate(names):
        x=extra[j].capitalize()
        a,b=SWITCH[(j+j//6)%len(SWITCH)]
        held.append(dict(d,side=a.format(x=x),revision=b.format(x=x),fresh=x,
                         later=ASK[(2*(j%3)+j//6+j%2)%len(ASK)]))
    for row in practice+held:
        assert row["side"]!=row["revision"]
        assert max(len(row[k]) for k in ("side","revision"))<=72
    assert len(set(r["side"] for r in practice))==len(practice)==COUNT
    assert len(set(r["fresh"] for r in held))==SIZE
    assert not set(ASK)&set(TEST)
    assert len(set(q["later"] for q in held))==len(ASK)
    before={str(r[k]).lower() for r in train for k in ("origin","current")}
    for r in held:
        cand=r["fresh"]
        assert cand.lower() not in before and cand in r["revision"] and cand in r["side"]
        assert not set(re.findall(r"[a-z]+",r["later"].lower()))&{
          "files","open","read","page","write","look","note","check",cand.lower(),r["origin"].lower()}
        assert len(r["later"])<=72
    return practice,held,sig(dict(study=info,course=practice,exam=held))
