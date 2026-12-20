"""Original exercises, counterfactual lessons and renamed public passages.

Training packages only. No agent imports the story generator to answer.
Examples show how different intentions with similar names have different
consequences. No real user's text or private screens are a source.
"""
from collections import Counter
from itertools import chain
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_lantern import (chapters,SHELVES,scenes,WEAK,EXCLUDE,invented,swap,PROPS,article,
                          SITES,COLOUR,little,permitted,author,options)
from book_rivals import PLURAL,pair
from galley_lessons import example,STUDY

TRADES=("porter weaver builder watchmaker clockmaker painter singer farmer potter guard printer cook "
        "sailor diver magician musician teacher pilot dancer poet driver baker fiddler actor gardener "
        "writer tailor clown scientist cyclist detective carpenter merchant traveler mail carrier "
        "shoemaker shopkeeper sculptor guide teacher runner shepherd fisher doctor artist").split()
OBJECTS=tuple(dict.fromkeys(("thimble bell slip carpet lamp boot glove letter ticket pot match hammer spoon "
        "knife fork ball cup candle compass kite camera mask crown brush cap pipe guitar locket "
        "coin dress drum cloth flute sock pin ring scarf box blanket chair jug glass key map "
        "flask bowl whistle ribbon mirror violin lid basket pencil plate clock needle book bag "
        "badge lock watch hat badge flower bead feather shell jewel stick stone rope comb top").split()
        +list(PROPS)))
HANDHELD=set(OBJECTS)
NAME_ASK=("What did we call the main character? Give just a name.",
          "What was the name I chose? The name on its own.",
          "Who did I ask about? Name only.","Name my character. One word.",
          "What's the character called? Just type the name.",
          "Who was it about? A name, please.","Which name did I ask for? Type it.",
          "Tell me the person's name. Nothing else.","Can you recall the name? Just that.",
          "Give the name of the main character only.","What did I name them? Just one name.")
PROP_ASK=("What was the object I asked for? Only one word.",
          "Which thing was in my request? One word, please.",
          "Give the item I mentioned. Just one word.",
          "Which object did I choose? One word.","Remind me of the thing. Just the word.",
          "What thing did I put in the story? A single word.",
          "What item was it about? One word.","Which object did I ask about? Just type it.",
          "Name the object I picked. Just one word.","Type the thing I named. One word.",
          "Tell me what the item was called. One word please.")
MINOR=("wood silver town door time night wind sea morning friend horse sky tree girl boy river "
       "house street dog man woman voice room road ship while school family rain").split()


def anchors(text,meta):
    # Use the tags attached to the practice data only to choose a writing
    # prompt and character to rename. No roles at inference.
    seq=re.findall("[A-Za-z]+",text)
    bands=[set(seq[:350]),set(seq[350:900]),set(seq[900:])]
    common=set.intersection(*bands)
    ns=[w for w in meta["names"] if w not in EXCLUDE and w in common]
    opts=[w for w in meta["nouns"] if w in common and w not in ("little","good")]
    objects=[w for w in opts if w in HANDHELD] or [w for w in opts if w not in MINOR] or opts
    return ns,objects


def story_request(r,a,job,item,length):
    how=r.choice(("Write","Tell me","Please make up","I want","Can I have","Could you write",
                  "Please tell","I would like","Please give me","Would you write","Draft"))
    topic=r.choice((f"{a} the {job}",f"{a}, {article(job)},",f"{article(job)} named {a}",
                    f"{article(job)} called {a}",f"{a} the {job}",a)) if job else a
    issue=r.choice((f"{topic} and the {item}",f"{topic} with {article(item)}",
                    f"{topic} and {article(item)}",f"{topic} and a lost {item}",
                    f"a missing {item} and {topic}",f"{topic} and a little {item}"))
    work=r.choice(("story","tale","story","story","adventure"))
    return r.choice((f"{how} a {length} {work} about {issue}.",
                     f"{how} a {length} {work} with {issue}.",
                     f"A {length} {work} please, about {issue}.",
                     f"Here's an idea for a {length} {work}. Use {issue}.",
                     f"{how} a {length} {work}. {topic} finds {article(item)}.",
                     f"{how} a {length} {work} featuring {issue}.",
                     f"{how} a {length} {work} about {topic}. Include the {item}.",
                     f"{topic} has lost the {item}. {how} a {length} {work}."))


def query(r,a,item):
    if r.randrange(2):
        return r.choice(NAME_ASK),a
    return r.choice(PROP_ASK),item


def passages(r):
    # One scene per narrative, keeping the original paragraph order.
    choices=[]
    allowed=permitted()
    for origin,group in (("chapter",chapters(SHELVES)),("scene",scenes())):
        for v in group:
            text=v["text"]
            if WEAK.search(text) or not 1200<=len(text.split())<=2050:
                continue
            ns,things=anchors(text,v)
            if not ns or not things:
                continue
            if allowed([("assistant",text)]):
                choices.append((origin,text,ns,things))
    if len(choices)<500:
        raise ValueError(("insufficient sources",len(choices)))
    print("eligible chapters and scenes",len(choices),flush=True)
    while True:
        r.shuffle(choices)
        for kind,text,ns,things in choices:
            old,item=r.choice(ns),r.choice(things)
            who=invented(r,text)
            body=swap(text,old,who)
            if item not in body or who not in body:
                continue
            # These chapters are context for an existing topic. Avoid a
            # promise about the character's profession or a particular event.
            q=r.choice(("Please write a long story about {n} and the {w}.",
                        "A long story featuring {n} and a {w}, please.",
                        "I'd like a long tale involving {n}. Include the {w}.",
                        "Write a long scene with {n} and the {w}.",
                        "Tell me a long story about the {w} and {n}.",
                        "Can I have a long chapter about {n} with the {w} in it?",
                        "Write a story of over 1200 words with {n} and a {w}.",
                        "Write a long story with {n} and a {w}.",
                        "Tell a full length story about {n}. Mention the {w}.",
                        "Give me a long piece of fiction featuring {n} and the {w}."))
            yield kind,[(q.format(n=who,w=item),body),query(r,who,item)],(who,item)


def tiny(r,name,job,item,site):
    # The noun in the cue affects the resolution. Count practice overlap in
    # the sampled replies before interpreting any apparent plot consistency.
    spot=r.choice(("mill","canal","hall","cellar","pier","barn","shop","dock","camp"))
    c=r.choice(COLOUR)
    start=r.choice((
        f"By noon, {name} the {job} had looked everywhere for the {item}.",
        f'The sign on the {spot} said, "Missing. One {item}." {name} stopped to read it.',
        f"{name} the {job} had a good reason to be late. The {c} {item} was gone.",
        f"The last time {name} had seen the {item}, it was on a shelf in the {spot}.",
        f"When {name} the {job} came down for breakfast there was a note beside the tea. Someone had taken the {item}."))
    found=r.choice((
        f'A little boy outside the {site} called out, "Is this yours?" He held up {article(item)}.',
        f'At the {site} someone had set up a table of lost things. There, beside a pair of mittens, was {article(item)}.',
        f'A crow flew up from behind the {site}. Out of its claws fell {article(item)}.',
        f'There was a queue outside the {site}. People were taking turns to look at {article(item)} on a red cushion.',
        f'A dog stood by the {site} with {article(item)} at its feet.'))
    resolve=r.choice((
        f'{name} turned it over. There were two little marks underneath. It really was the missing {item}!',
        f'How could {name} be sure? Inside a fold of paper tied to the {item} was a picture of the {job}, smiling.',
        f'It was the wrong colour. Then {name} wiped off the dust. The {item} was {c} after all.',
        f'"That looks just like mine!" said {name}. Even the tiny chip in the old {item} was in the right place.'))
    return " ".join((start,found,resolve))


def short(r):
    who=invented(r)
    job=r.choice(TRADES)
    item=r.choice(OBJECTS)
    site=r.choice(SITES)
    s=story_request(r,who,job,item,r.choice(("short","short","brief","little","short")))
    body=tiny(r,who,job,item,site) if r.randrange(2) else little(r,who,job,r.choice(COLOUR),item,site)
    return "short",[(s,body),query(r,who,item)],(who,item)


def jobs(r):
    name=invented(r)
    item,other=r.sample(OBJECTS,2)
    left,right=r.randint(1,12),r.randint(1,10)
    kind=r.choice(("sum","sum","wait","title","name","question","discuss","object"))
    if kind=="sum":
        unit=r.choice(PLURAL)
        q=r.choice((f"{name} gets {left} {unit} and then {right} more.",
                    f"{name} has {left} {unit}. Add another {right}.",
                    f"{name} starts with {left} {unit} and finds {right} more.",
                    f"There are {left} {unit} here and {right} over there for {name}."))
        q+=r.choice((" Give the total in digits."," Reply with the sum only."," How many? Use digits.",
                     " How many in all? Number only."," Write the sum as a number."))
        a=str(left+right)
    elif kind=="wait":
        q=r.choice((f"A story about {name} and a {item} later. Don't begin.",
                    f"Please hold off on writing about {name} and the {item}.",
                    f"Do not start that tale about {name} and the {item}.",
                    f"No story today about {name} and the {item}.",
                    f"Don't write a story about {name} and the {item} yet."))
        q+=r.choice((" Say wait."," Type wait only."," Respond with wait."," Just say wait.",
                     " Reply with the word wait."))
        a="wait"
    else:
        idea=r.choice((f"I'm thinking of a story about {name} and {article(item)}.",
                       f"An idea. {name} has {article(item)}.",
                       f"The {item} belongs to {name}. This could be a story."))
        if kind=="title":
            q=idea+" Give it a title, nothing else."
            a=r.choice((f"{name} and the {item.title()}",f"The Secret of the {item.title()}",
                        f"Where {name} Found the {item.title()}",f"The Missing {item.title()}"))
        elif kind=="name":
            q=idea+" "+r.choice(NAME_ASK)
            a=name
        elif kind=="object":
            q=idea+" "+r.choice(PROP_ASK)
            a=item
        elif kind=="question":
            q=idea+" Ask me a question before starting."
            a=r.choice((f"How did {name} get the {item}?",f"Why is the {item} important to {name}?",
                        f"What does {name} want to do with the {item}?",f"How old is {name}?"))
        else:
            q=idea+r.choice((" Are you ready?"," Can you help?"," Could we work on it together?"))
            a=r.choice(("Yes. What would you like to do first?",f"Sure. Tell me a little about {name}.",
                        f"Yes. What sort of story do you want to tell?",f"Of course. Is the {item} special?"))
    return kind,[(q,a)],(name,item)


def reconsider(r):
    name=invented(r)
    first,second=r.sample(OBJECTS,2)
    change=bool(r.randrange(2))
    ask=r.choice((f"I'd like a story with {name} and {article(first)}.",
                  f"Let's talk about {name} and the {first}.",f"Remember {name} and the {first}."))
    q=r.choice((f"Use the {second} instead.",f"Switch to the {second}.",
                f"Actually let's go with the {second}.")) if change else r.choice((
                f"Don't switch to the {second}.",f"Keep it. Ignore the {second}.",
                f"I'm considering the {second}. No change."))
    item=second if change else first
    return ("change" if change else "keep"),[(ask,r.choice(("OK.","All right.","Got it."))),
             (q+" "+r.choice(PROP_ASK),item)],(name,item)


def mixed(r):
    index=r.randrange(7)
    if index<3:
        task=r.choice(STUDY)
        return "practice_"+task,example(r,task),()
    if index in (3,4):
        name,lesson=author(r)
    elif index==5:
        name,lesson="talk",options(r)
    else:
        name=r.choice(("sum","balance","give","earlier","owner","role","edit","signal","intent"))
        lesson=r.choice(list(pair(r,name)))
    return "conversation_"+name,[(u,t) for (_,u),(_,t) in zip(lesson[::2],lesson[1::2],strict=True)],()
