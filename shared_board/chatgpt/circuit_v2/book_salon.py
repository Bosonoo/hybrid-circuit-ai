"""Practice only. Varied jobs, fictional dialogue and conversational edits."""
from pathlib import Path
from random import Random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_supplement import public,activate
from book_shelves import load
from book_cast import (SKIP,FORBIDDEN,HELD,restrictions,key,signature,reserved,ROOT,Tokenizer,make,
                       turns,ROLES,PEOPLE,ITEMS,LOC,invent)
from book_practice import article
from book_course import suitable,WEAK,interleave
from book_chronicle import discussion
from vellum_cases import excluded

SALT=21474401


def accept():
    names,exclude=excluded()
    block=exclude|HELD
    earlier=restrictions()
    skip=names|SKIP|{"tarn","linny","pipton","dovi","kesa","caper","zilo","moss","eve"}
    def allowed(session):
        if earlier(session):
            return False
        for who,t in session:
            if who=="user" and key(t) in block:
                return False
        words=set(re.findall(r"[a-z]+"," ".join(t for _,t in session).lower()))
        return not words.intersection(skip) and not any(k<=words for k in FORBIDDEN)
    return allowed


def dialogue(r):
    # Use dialogue as a subject of discussion. Do not label a child, parent,
    # teacher or friend as being the assistant.
    role=re.compile(r"[*]{2}([^*\n]{1,25})[*]{2}:")
    with public.check("turntrain").open(encoding="utf8") as f:
        for line in f:
            pieces=role.split(line.replace("\\n"," "))
            if len(pieces)<13:
                continue
            who=pieces[1::2]
            n=min(10,len(who))
            if who[0]==who[1] or any(who[j]!=who[j%2] for j in range(n)):
                continue
            said=[" ".join(t.split()).strip(" \t'\"“”") for t in pieces[2:2*n+1:2]]
            if any(not suitable(s,360) or WEAK.search(s) or "**" in s for s in said):
                continue
            j=r.randrange(3,n)
            topic="\n".join(w+": "+t for w,t in zip(who[:j],said[:j],strict=True))
            request=r.choice(["Suggest the next line for ","What could we have ","Write just the next line for "])
            q=topic+"\n"+request+who[j]+(" say next?" if request.startswith("What") else ".")
            yield turns(q,said[j])


def options(r):
    name=r.choice(PEOPLE) if r.random()<.65 else invent(r)
    role=r.choice(ROLES)
    thing,extra=r.sample(ITEMS,2)
    place=r.choice(LOC)
    story=f"{name} the {role}"
    obj=f"the {thing}"
    small=r.choice([
        f"{name} the {role} heard a tapping sound inside {obj}. Out came a very small {role}, asking for {article(extra)}.",
        f"Nobody at the {place} knew {name} the {role} could sing. Then one morning {obj} began to sing along.",
        f"{name} the {role} found a message on {obj}. It was a map of the {place}, with a cross beside {article(extra)}.",
        f"At the {place}, {name} the {role} went looking for {obj}. It was just where {name} had left it, under {article(extra)}.",
        f"Every night {name} the {role} would hide {obj}. Every morning it came back with a new drawing on it."])
    query=r.choice([f"What would {name} like to do?",f"How does {name} find {obj}?",
                    f"What should {name} do with {obj}?",f"Who will help {name}?"])
    opener=r.choice(["Can you help me with ","I'm thinking about ","I have an idea for ","I'd like to work on "])
    job=r.choice(["a story","a comic","a note","a picture book","a play","a scene","a little drawing"])
    idea=opener+job+f" about {story} and {obj}."
    confirm=r.choice(["Sure. What would you like to do with it?","Would you like me to start?",
                      "How would you like me to help?","Sure. What do you want me to do first?"])
    wait=r.choice(["I'll wait.","All right. I'll hold off.","Let me know when you're ready.","Sure. I'll wait."])
    title=r.choice([f"{name} and the {thing.title()}",f"Where {name} Found the {thing.title()}",
                    f"The {role.title()} and the {thing.title()}"])
    more=r.choice(["Now ","All right, ","Great, ","Actually, ","If you can, ","Please "])
    second=r.randrange(11)
    if second==0:
        return turns(idea,confirm,"No. Don't write it yet.",wait,more+"give me one title.",title)
    if second==1:
        return turns(idea+" Don't begin. Ask one thing.",query,
                     "Leave the rest to me. Just give me a title.",title)
    if second==2:
        return turns(idea,confirm,more+"make up a tiny story.",small,
                     "Wait for me before doing anything else.",wait)
    if second==3:
        return turns(idea+" Just a title, please.",title,more+"write a short story.",small,
                     "What was the title?",title)
    if second==4:
        return turns(idea+" Please wait.",wait,"What are you waiting for?",
                     r.choice(["I'm waiting for you to ask me to begin.",
                               "For you to tell me whether to start.","Your permission to start."]))
    if second==5:
        return turns(idea,confirm,more+"suggest one opening sentence.",small.split(". ")[0]+".")
    if second==6:
        return turns(idea+" Just one question.",query)
    if second==7:
        return turns(idea+" Give me three things I could use at the "+place+".",
                     "\n".join(f"{j}. {x}" for j,x in enumerate(r.sample(ITEMS,3),1)))
    if second==8:
        return turns(idea,confirm,more+"write two captions for the first two panels.",
                     f"1. {name} the {role} arrives at the {place}.\n2. {name} spots {obj}.")
    if second==9:
        return turns(idea+" I am asking for ideas only.",query,
                     "Did you change the file?",r.choice(["No.","No. We're just talking about it.",
                     "No. I haven't changed it."]))
    return turns(idea+" I need help with something else first.",confirm,
                 "Repeat this word exactly. "+extra,extra,
                 "Back to the first idea. Who was it about?",name+" the "+role+".")


def samples(group,counts):
    assert group=="salon"
    r=Random(SALT)
    allow=accept()
    def tasks():
        while True:
            yield options(r)
    stream=interleave(r,{"natural":(47,(v for _,v in discussion(r))),"voices":(10,dialogue(r)),
                         "tasks":(43,tasks())})
    known=set().union(*(reserved(k)[0] for k in ("chat","lessons","fiction")))
    for k,v in stream:
        mark=signature(v)
        if mark in known or not allow(v):
            counts["discard"]+=1
            continue
        known.add(mark)
        counts[k]+=1
        counts[k+"_bytes"]+=sum(len(t.encode()) for _,t in v)
        counts["multi"]+=len(v)>2
        yield v


if __name__=="__main__":
    load()
    activate()
    make("salon",3,Tokenizer.from_file(str(ROOT/"alphabet.json")),8000000,sampler=samples)
