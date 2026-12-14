"""Separate Q1 user-side scripts and answer keys. No training code imports this file."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,words,forms
from project import Spoken
from social_course import CODES,ACTS,SOCIAL,FORMS,lines,group,Practice

SETS = 128
B = 4*SETS
HELD = {
    "hello":("Hey, are you there?","Hello, let's talk!","Hi, I'm new here.","Hello, anyone there?"),
    "user":("Everyone calls me {x}.","My own name is {x}.","You can use the name {x} for me.",
            "{x} is my name."),
    "animal":("I've got a {p} called {x}.","The name of my little {p} is {x}.",
              "I gave my {p} the name {x}.","My {p} answers to the name {x}."),
    "visitor":("My {p} is here beside me.","Just now my {p} came over.",
               "I have brought my {p} along.","It is my {p} who is visiting today."),
    "together":("Would you say hello to us by name?","Please greet the two of us.",
                "Say hi to both of us now.","Could you greet me and my pet?"),
    "options":("What fun things could we do?","What are some things we could do together?",
               "Any ideas for things we can do?","Can you suggest a few activities?"),
    "choice":("I would love to {a} now.","We'd like to {a} please.",
              "Let's all {a}.","I choose to {a} with you."),
    "join":("Would my pet be able to join in?","Can my pet join in as well?",
            "Is my pet allowed to play along?","Could we let my pet do it with us?"),
    "other":("And what about my other pet?","Can we include the other pet too?",
             "What if my other pet wants to come?","Could my other one join in as well?"),
    "remember":("Which pet was the one who visited?","Which of them was here at the start?",
                "Who did I bring with me today?","Remind me which pet came along first."),
    "bye":("I must go. Bye!","See you another day!","I have to leave now.",
           "I will talk to you later. Bye!")
}
SOCIAL_HELD = (
    ("Good morning, friend!","Hi, good morning to you.","Hello this morning!","It's morning, hello!"),
    ("Hello on this fine afternoon.","Hi, good afternoon to you!","It's afternoon, hello!","Good afternoon there!"),
    ("I am off to bed now.","Time to say good night!","I'm going to sleep now.","Good night, friend!"),
    ("How are you feeling today?","How is it going today?","How have you been lately?","How are things with you?"),
    ("Thanks for helping me!","A big thank you!","Thank you so much for that.","Many thanks to you."),
    ("I'd like to be your friend.","Do you want to be friends with me?","Can you be a friend to me?","Could we be friends?"),
    ("What kind of food do you eat?","Do you have anything you like to eat?","What food do you enjoy?","Can you eat food?"),
    ("I'm feeling very hungry.","I could eat something now.","I am getting hungry now.","I feel like a snack."),
    ("I just made a new drawing.","I finished drawing something.","I have drawn a picture.","I did a drawing today."),
    ("I played a game this afternoon.","I have just finished playing a game.","I had a great game.","I tried a game today."),
    ("I made up a new story today.","I finished writing my story.","I wrote my own story.","I just made up a story."),
    ("I have been singing today.","I sang a song this morning.","I just finished a song.","I did some singing."),
    ("I'm feeling so happy today.","I am happy about something.","I'm really happy now!","I feel very happy today."),
    ("I'm a little sad today.","I'm feeling quite sad.","I feel so sad today.","I am a bit sad."),
    ("I am so bored today.","I feel really bored.","I'm feeling a bit bored now.","I have nothing fun to do."),
    ("What are your hobbies?","What do you enjoy for fun?","What do you like doing for fun?","What do you do to have fun?"),
    ("What kinds of things can you do?","What can you help with here?","What do you know how to do?","What are your skills?"),
    ("Do you enjoy the rain?","How do you feel about rain?","It is a rainy day here.","Do you like it when it rains?"),
)


def text_id(s):
    # Ignore punctuation, capitalization and whitespace for the overlap check.
    return tuple(w.lower() for w in words(s) if w[0].isalnum())


def new_names(rng,d,c,n,used):
    banned = set(c.inp)|{v.lower() for v in d["novel"]}|{v.lower() for family in d["values"] for v in family}
    out = []
    onset = list("bcdfghklmnprstvwz")
    while len(out)<n:
        x = "".join(rng.choice(onset)+rng.choice(list("aeiou")) for _ in range(int(rng.integers(2,6))))
        if x not in banned and x not in used:
            out.append(x.capitalize())
            used.add(x)
    return out


def fixed_lines(d,grammar):
    # Includes the expanded versions of every choice.
    all_lines = set()
    for pet in (0,1):
        for a in range(4):
            for j in range(max(map(len,grammar.values()))):
                for x,y in lines(d,grammar,pet,a,0,[j]*len(CODES)):
                    value = x.format(me="VALUE",dog="VALUE",cat="VALUE")
                    all_lines.add(text_id(value))
                    assert len(words(value))<=16 and len(words(y))<=18
    return all_lines


def check(d,p,reserved=HELD,chats=SOCIAL_HELD,grammar=FORMS,extra=()):
    c = Spoken(d)
    ds = Practice(d,c,grammar)
    assert not ds.outside,ds.outside
    train = {text_id(q) for q,_,_ in d["ordinary"]}
    train |= {text_id(f[2]) for _,_,f in d["ordinary"] if f}
    for pet in (0,1):
        t,a = forms(d,pet)
        train |= {text_id(q.format(v="VALUE")) for q in t+a}
    test = {text_id(r["q"]) for r in p["test"] if r["set"]=="small talk new"}
    new = fixed_lines(d,grammar)|{text_id(q) for _,qs in SOCIAL for q in qs}|set(extra)
    assert not test&new,test&new
    assert len(chats)==len(SOCIAL)>=16 and all(len(h)==4 for h in chats)
    blind = {text_id(q) for lines in chats for q in lines}
    assert len(blind)==4*len(SOCIAL)
    blind |= fixed_lines(d,reserved)
    assert not blind & (new|train|test),sorted(blind&(new|train|test))
    # Also protect the earlier blind panels. Rebuild the candidate
    # practice inventory instead of relying only on the short corpus.
    from contrasts import Contrasts
    from contrast_panels import withheld,EDITS,AGAIN
    from refer_panels import held,CHANGED,MORE
    from reserve import held as original
    old = {text_id(s.format(v="VALUE")) for t in range(8)
           for g in (original(t,0),original(t,1),held(t),withheld(t)) for part in g for s in part}
    old.update(text_id(s.format(v="VALUE")) for s in EDITS+AGAIN+CHANGED+MORE)
    used = Contrasts(d,c).forms
    former = {text_id(s.format(v="VALUE")) for s in used}
    assert not new&old and not blind&(former|old)
    assert old&former=={text_id("Repeat what I told you please.")}
    print("One older punctuation-only overlap",sorted({s for s in used if text_id(s) in old&former}))
    from refer_panels import pairs
    from contrast_panels import FRESH
    for seed in range(1,4):
        cases = pairs(d,p,"B",seed,FRESH["salt"],FRESH["reserve"])[0]
        n = sum(text_id(x["lines"][4]) in old&former for x in cases[:len(cases)//2])
        print("F1R second withheld panel, affected pairs",seed,n,len(cases)//2)
    return len(new),len(blind)


def panel(d,p,c,seed,label,used,salt=810447,held=HELD):
    assert label in ("F","B","L")
    rng = np.random.default_rng([salt,seed,ord(label)])
    names = new_names(rng,d,c,SETS*3,used)
    grammar = held if label=="B" else FORMS
    filler = [u["q"] for u in p["test"] if u["set"]=="new pairing"]
    stories = []
    lengths = [len(grammar[group(key)]) for key in CODES]
    choices = [(a,(a+offset)%4) for offset in (1,2,3) for a in range(4)]
    options = (choices*11)[:SETS]
    rng.shuffle(options)
    count = np.zeros((2,4),int)
    for i,(a,b) in enumerate(options):
        order = int(rng.integers(2))
        picks = rng.integers(lengths)
        owner,dog,cat = names[3*i:3*i+3]
        distract = list(rng.choice(filler,24)) if label=="L" else []
        for pet,act in ((0,a),(0,b),(1,a),(1,b)):
            count[pet,act] += 1
            story = lines(d,grammar,pet,act,order,picks)
            def fill(t):
                return t.format(me=owner,dog=dog,cat=cat)
            script = [(k,fill(q),fill(r)) for k,(q,r) in zip(CODES,story)]
            script[8:8] = [("filler",x,None) for x in distract]
            assert all(0<len(words(q))<=16 and (r is None or len(words(r))<16) for k,q,r in script)
            stories.append(dict(script=script,owner=owner,pet=pet,present=(dog,cat)[pet],
                                other=(cat,dog)[pet],activity=ACTS[act]))
        root = stories[-4]
        for n,changes in enumerate(([7],[4],[4,7]),1):
            partner = stories[-4+n]
            assert [j for j,(x,y) in enumerate(zip(root["script"],partner["script"])) if x[1]!=y[1]]==changes
    assert (count==64).all() and len(stories)==B
    return stories


def everyday(chats=SOCIAL_HELD):
    return [(q,a) for (a,_),story in zip(SOCIAL,chats) for q in story]


def cases(d,p,c,seed,salt=810447,held=HELD,chats=SOCIAL_HELD):
    used = set()
    stories = {k:panel(d,p,c,seed,k,used,salt,held) for k in ("F","B","L")}
    assert len(used)==9*SETS
    tests = everyday(chats)
    assert all(len(words(q))<=16 and len(words(a))<16 for q,a in tests)
    checksum = hashlib.blake2b(json.dumps([stories,tests],sort_keys=True).encode(),digest_size=12).hexdigest()
    return stories,tests,checksum


if __name__=="__main__":
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    print(check(d,p))
    for s in range(1,4):
        print(s,cases(d,p,Spoken(d),s)[2])
