"""Practice only. Matched alternate openings for a conversation with a long or short answer."""
from collections import defaultdict
import random
import re
from autograph_course import JOBS,ITEMS,NAMES,WHO,CURRENT,JOB,OBJECT,EDIT,MAY,OTHER
from scriptorium_cases import EXTRA,old
from orchard_pack import population,load,activate,permitted,swap,FORBID,NEVER

FIRST=(
    "{n} was a {j} who had been looking for a {o}.",
    "{n}, a {j}, had never seen a {o} like this one.",
    "{n} was the {j} who found the {o}.",
    "{n}, the village {j}, remembered the {o} very well.",
    "{n} the {j} decided to tell the story of the {o}.",
    "{n} the {j} once came across a {o} by chance.",
    "{n} spent years working as a {j} before finding the {o}.",
    "{n}, the youngest {j} in town, had a {o} to return.")
BEGIN=(
    "I want a first sentence for a tale about a {j} and a {o}. Start it with a name you choose.",
    "Choose a name for a {j} who has a {o}. Put it first in one opening sentence, please.",
    "I'd like one sentence that starts a story of a {j} with a {o}. Make up a name and lead with it.",
    "First sentence only. A {j} came across a {o}. Pick your own name for the hero and use it first.",
    "A {j} and a {o} are in my story. Write an opening line, starting with a name of your choosing.")
CONTINUE=(
    "More please. Write me a long story about that person.",
    "Tell me a long story that carries on with this.",
    "Now give me the whole adventure, please. Make it a long tale.",
    "Please go on. I'd like a long story right through to the end.",
    "Carry on. Make it a long story with that character.",
    "I want a long adventure from there. Keep writing.")
FRESH=(
    "Write a long story about a {j} with a {o}. You decide on the name. Put it first.",
    "Tell a long tale in which a {j} finds a {o}. Make up a name and put it at the start.",
    "Write me a long adventure for a {j} who owns a {o}. Pick the name yourself and begin with it.",
    "A long story about a {j} and a {o} please. Choose a name to be your first word.",
    "I would like a long story. Make a {j} find a {o}. Start with a name of your own choice.",
    "Give me a long tale. Pick a name to begin with. The hero is a {j} carrying a {o}.")
BRIEF=(
    "Tell me a very short story about a {j} and a {o}. Pick a name and begin with it.",
    "A {j} and a {o}. Write a few sentences. Begin with the name you decide on.",
    "Please make up a little tale about a {j} with a {o}. Lead with your choice of name.",
    "Give me a short tale about a {j} who finds a {o}. Choose the name to start with.")
SMALL=(
    "The {o} belonged to a child. {n} put up a notice at the gate. By teatime the child was there to claim it.",
    "It was a gift from the mayor. At first {n} was embarrassed. The next day the two of them went for a walk.",
    "Everyone wanted it. After some thought, {n} took the {o} to the school so everyone could share it.",
    "A stranger said the {o} was hers. When {n} asked her to describe it, she went red and ran off.",
    "Every night the {o} moved closer to the door. One night {n} stayed awake and caught the dog in the act.",
    "There was no room at home for the {o}. A man from the museum came by. Soon {n} was showing him the way upstairs.",
    "Nobody answered the door. The next morning {n} tried again. This time an old man came out to say thank you.",
    "The river had flooded. A boy took {n} across in his boat. When they reached the bank they saw the {o} was gone.",
    "The rain stopped. A traveller pointed out a gap in the fence. Looking through it, {n} saw a little girl in tears.",
    "A note on the {o} said to be careful. For a week {n} left it alone. On Friday the note began to sing.")
HELD={w for pair in EXTRA for w in pair}|{r[k] for r in old.rows("begin") for k in ("job","item")}
POSITIONS=tuple(j for j in JOBS if j not in HELD)
THINGS=tuple(q for q in ITEMS if q not in HELD)


def available(allow,s):
    return not FORBID.search(s) and not NEVER.search(s) and allow([("assistant",s)])


def materials(codec):
    load()
    activate()
    allow=permitted()
    pop,types=population(allow)
    pool=[]
    for token,t,people,things in pop:
        terms=[q for q in things if q not in HELD and q[0] not in "aeiou"]
        if terms:
            pool.append((token,t,people,terms))
    classes=defaultdict(list)
    for name in NAMES:
        if available(allow,name):
            tag=tuple(len(codec.encode(s+name).ids) for s in (""," "))
            classes[tag].append(name)
    eligible=[x for x in classes.values() if len(x)>=5]
    assert len(pool)>=70 and sum(map(len,eligible))>=20
    return allow,pool,eligible,types


def borrow(rng,words,body):
    # Use a pair with comparable lengths on both lexical boundaries.
    for _ in range(50):
        group=rng.choice(words)
        names=rng.sample(group,3)
        if not any(re.search(r"\b"+re.escape(n)+r"\b",body,re.I) for n in names):
            return names
    raise RuntimeError("name choice")


def script(rng,long,candidate,names,mode):
    if long:
        proof,body,people,terms=candidate
        who=rng.choice(people)
        item=rng.choice(terms)
        if who.lower()==item:
            return
    else:
        proof,body,who=None,"",""
        item=rng.choice(THINGS)
    job=rng.choice([q for q in POSITIONS if item!=q])
    n,b,c=borrow(rng,names,body)
    opening=rng.choice(FIRST)
    start=rng.choice(BEGIN if mode%2 else FRESH if long else BRIEF)
    follow=rng.choice(CONTINUE) if long else "Write a few more sentences to finish that story."
    small=rng.choice(SMALL)
    ask=rng.choice(WHO)
    ask_item=rng.choice(OBJECT)
    ask_job=rng.choice(JOB)
    topic=("name","item","job","other","name","possible","change","other")[(mode//2)%8]
    notes={"possible":rng.choice(MAY),"other":rng.choice(OTHER),"change":rng.choice(EDIT)}
    if topic in ("possible","change"):
        ask=rng.choice(CURRENT)
    def lesson(name):
        fields=dict(j=job,o=item,n=name,alt=c)
        first=opening.format(**fields)
        rest=swap(body,who,name) if long else small.format(**fields)
        prompt=start.format(**fields)
        assert name not in prompt.split()
        if mode%2:
            talk=[(prompt,first),(follow,rest)]
        else:
            talk=[(prompt,first+("\n\n" if long else " ")+rest)]
        if topic in notes:
            talk.append((notes[topic].format(**fields),"OK"))
        if topic=="item":
            talk.append((ask_item,item))
        elif topic=="job":
            talk.append((ask_job,job))
        else:
            talk.append((ask,c if topic=="change" else name))
        return talk
    return (proof,topic,job,item,(n,b),(lesson(n),lesson(b)))
