"""MOOR practice. One ordinary stream per example. Targets are answers only."""
from collections import Counter
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_lantern import (ROOT,Tokenizer,ROSTER,SITES,PROPS,COLOUR,permitted,load,activate,
                          make,key,signature,reserved,materials,turns,little,invented)
from book_cast import BRIDGES,REMEMBER,STOP
from book_rivals import PLURAL,BRIEF
from keel_cases import HIDDEN,DURATIONS,samples as held
SEED=27710244
BLOCK={key(s) for d in DURATIONS for h in held(d) for s in h["prompt"]+h["questions"]}
JOBS=list(dict.fromkeys(ROSTER+("lawyer builder vet inventor sailor teacher gardener farmer actor "
       "runner nurse coach leader cook mechanic detective host captain designer painter pilot "
       "clown mother friend hero judge visitor writer drummer singer dancer hero musician "
       "reporter prince uncle aunt father acrobat librarian baker explorer shopkeeper").split()))
SETTING=("play movie book adventure game match team story crew club party mystery contest "
         "comic article picture story shop trip concert school project").split()


def alphabet(r):
    if r.random()<.55:
        parts=r.choice([2,3,3])
        return "".join(r.choice("bdfghjklmnprstvz")+r.choice("aeiou")+
                       r.choice(["","","","r","l","n","s"]) for _ in range(parts)).capitalize()
    return invented(r)


def side_task(r):
    pick=r.choice
    if r.random()<.40:
        return pick(BRIDGES)
    a=r.randrange(3,14)
    b=r.randint(1,min(20-a,a-1))
    thing=pick(PLURAL)
    give=r.random()<.5
    task=pick(["A question about something else. ","Before we finish, ","","Another thing. ",
               "Quick question. ","On a different subject. ","Just for fun, "])
    n=a-b if give else a+b
    part=pick([f"I had {a} {thing} and "+("lost" if give else "found")+f" {b}. How many do I have now?",
               f"Start with {a} and "+("subtract" if give else "add")+f" {b}. What is the result?",
               f"There were {a} {thing}. If I "+("take" if give else "add")+
               f" {b}, how many {thing} will there be?"])
    return task+part+pick([" Number only."," Just give me the number."," One number.","", " No explanation."]),str(n)


def interruption(r):
    if r.random()<.4:
        return side_task(r)
    item=r.choice(PROPS)
    colour=r.choice(COLOUR)
    place=r.choice(SITES)
    question=r.choice([f"I need to put something on a label for a package going to the {place}. "
                       f"The package holds a {colour} {item}. How do I spell the colour? Write it once.",
                       f"I have a quick question about an order that arrived this morning. I ordered a {colour} "
                       f"{item} for a friend who lives near the {place}. Tell me what colour I ordered. Just the word."])
    answer=colour.capitalize()+"."
    if r.random()<.5:
        question,answer=side_task(r)
        question="I'll come back to our project shortly. Right now this is the question I have. "+question
    return question,answer


def recollect(r,role):
    ask=r.choice([f"What name should I use for the {role}?",f"Who's the {role}?",
                  f"Which name are we keeping for the {role}?",f"Who is the {role} now?",
                  f"Remind me of the {role}'s name.",f"Give me our final name for the {role}.",
                  f"What is the {role} called again?",f"And who did we pick for the {role}?",
                  f"What name have we agreed on for the {role}?",f"Who did I say would be the {role}?",
                  f"Can you recall who the {role} is?",f"Whose name is down as the {role}?"])
    return (r.choice(["","","","Back to that. ","By the way, ","About my choice. ","One more thing. "])+ask+
            " "+r.choice(BRIEF+["Just the name.","The name only.","Don't say anything else.",
                                "No explanation.","Only the current name."])).strip()


def lesson(r):
    # Names can disagree between a confirmed edit and a subsequent mention.
    # Balance which one is correct and vary how much of the choice was echoed.
    pick=r.choice
    people=[]
    while len(people)<4:
        name=alphabet(r)
        if name.lower() not in {s.lower() for s in people}:
            people.append(name)
    a,b,c,d=people
    count=1 if r.random()<.46 else 2
    jobs=r.sample(JOBS,count)
    setting=pick(SETTING)
    ending=pick(["",".",""])
    options=[pick([f"{a} is my {jobs[0]}.",f"The {jobs[0]} is called {a}.",
                   f"In the {setting} there's a {jobs[0]} named {a}.",
                   f"I'm calling the {jobs[0]} {a}."]),
             ""]
    if count==2:
        options[1]=pick([f"My {jobs[1]} is {b}.",f"I also have {b} as the {jobs[1]}.",
                         f"The {jobs[1]} is called {b}.",f"{b} is going to be our {jobs[1]}."])
    lead=pick(["Please remember this. ","","",f"We're planning a {setting}. ",
               "Let's keep track of the people. ",f"I need some help with my {setting}. "])
    intro=lead+" ".join(options).strip()
    if r.random()<.33:
        intro+=pick([" Acknowledge this."," Just tell me that you understand.",
                     " Don't write it yet."," Just keep that in mind."])
    lesson=turns(intro,pick(REMEMBER))
    final=[a,b][:count]
    if r.random()<.18:
        i=r.randrange(count)
        lesson+=turns(recollect(r,jobs[i]),final[i]+ending)
    def change(i,name,confirmed):
        job=jobs[i]
        old=final[i]
        if confirmed:
            s=pick([f"I've changed my mind. Make the {job} {name}.",
                    f"Actually {name} is the {job} now.",
                    f"Please change the {job}'s name from {old} to {name}.",
                    f"Swap {old} for {name} as {job}. That's decided.",
                    f"Here's a correction. The {job} is {name} rather than {old}.",
                    f"The {job} will go by {name} from now on.",
                    f"Let's use {name} instead of {old}.",
                    f"Just to settle it, call the {job} {name}."])
            final[i]=name
            if r.random()<.24:
                return turns(s+pick([" Repeat that name only."," Give me the new name in one word.",
                                     " What is the new name? Just the name."]),name+ending)
            return turns(s,pick(REMEMBER))
        s=pick([f"I'm wondering if {name} would be better for the {job}. Don't make that change yet.",
                f"What if I used {name} as the {job}? I'm thinking aloud. Just wait.",
                f"The {job} could be {name}. Keep things as they are for now.",
                f"Consider {name} for the {job} someday. It's only an idea.",
                f"{name} might suit the {job}. Please leave everything as it is for now.",
                f"I almost picked {name} for the {job}. Wait for me to decide.",
                f"I haven't decided about {name} as {job}. Don't do anything yet."])
        return turns(s,pick(STOP))
    chosen=r.randrange(count)
    changed=r.random()<.78
    if changed:
        lesson+=change(chosen,c,True)
    if r.random()<.27:
        lesson+=turns(*side_task(r))
    committed=r.random()<.38
    if r.random()<.81:
        i=r.randrange(count)
        lesson+=change(i,people[chosen] if changed and r.random()<.44 else d,committed)
    else:
        committed=False
    delay=r.choices([0,1,2,3,4,6],[32,27,20,10,7,4])[0]
    for _ in range(delay):
        lesson+=turns(*interruption(r))
    ask_order=r.sample(range(count),count)
    if r.random()<.27:
        ask_order=ask_order[:1]
    for i in ask_order:
        lesson+=turns(recollect(r,jobs[i]),final[i]+ending)
    if r.random()<.21:
        i=r.randrange(count)
        obj=pick(PROPS)
        s=pick([f"Write a two sentence scene about the {jobs[i]} and a {obj}.",
                f"Give me two sentences with the {jobs[i]}'s current name and the word {obj}."])
        lesson+=turns(s,little(r,final[i],jobs[i],pick(COLOUR),obj,pick(SITES),True))
    return ("single" if count==1 else "binding"),lesson


def permitted_session():
    check=permitted()
    def allow(visit):
        return not any(HIDDEN.search(t) or (k=="user" and key(t) in BLOCK) for k,t in visit) and check(visit)
    return allow


def samples(group,counts):
    assert group=="moorings"
    r=random.Random(SEED)
    old=materials(r,"situations")
    known=set().union(*(reserved(g)[0] for g in ("chat","lessons","fiction")))
    allow=permitted_session()
    while True:
        tag,history=lesson(r) if r.random()<.26 else next(old)
        identity=signature(history)
        if identity in known or not allow(history):
            counts["excluded"]+=1
            continue
        known.add(identity)
        counts[tag]+=1
        counts[tag+"_replies"]+=len(history)//2
        counts[tag+"_answer_words"]+=sum(len(t.split()) for k,t in history if k=="assistant")
        yield history


if __name__=="__main__":
    load()
    activate()
    make("moorings",3,Tokenizer.from_file(str(ROOT/"alphabet.json")),sampler=samples)
